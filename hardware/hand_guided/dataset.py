"""Store and read two-view hand-guided OpenArm demonstrations. No ROS dependency."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import cv2
import numpy as np

VIEWS = ("chest", "left")
BASE = "openarm_body_link0"
TIP = {s: f"openarm_{s}_fingertip_center" for s in ("right", "left")}
JOINTS = [f"openarm_{side}_{joint}" for side in ("right", "left")
          for joint in [*(f"joint{i}" for i in range(1, 8)), "finger_joint1"]]
PHASES = {"start": "approach", "grasp": "carry", "place": "withdraw"}
NEXT = {"waiting": "start", "approach": "grasp", "carry": "place", "withdraw": "done"}
MAX_GAP_NS = 400_000_000


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def new_directory(root):
    root = root.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root)).resolve()


class Session:
    def __init__(self, folder, cameras, serials, *, continuous=False):
        self.folder = folder
        self.continuous = continuous
        self.meta = dict(version=3 if continuous else 2, task="pick and arrange three cod snack bags", status="incomplete",
                         camera_mounts={"chest": "chest", "left": "fixed_left"}, camera_topic_roots=cameras,
                         camera_serials_operator=serials, base_from_camera={v: None for v in VIEWS},
                         pose_reference=BASE, pose_format=["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
                         tip_frames=TIP, velocity_units=(["rad/s"] * 7 + ["m/s"]) * 2,
                         effort_units=(["Nm"] * 7 + ["N"]) * 2,
                         joint_names=JOINTS, joint_units=(["rad"] * 7 + ["m"]) * 2,
                         depth_metres_per_unit=.001, attempts=[], completed_bags=0, frames=0,
                         max_frame_skew_ns=0, max_frame_gap_ns=0)
        if continuous:
            self.meta.update(recording_layout="continuous_three_bags", target_bags=3,
                             bag_count_source="operator_confirmation_at_finish")
        self.phase = "waiting"
        self.pending = None
        self.stream = None
        self.active = None
        self.previous_stamps = self.previous_tips = None
        self.calibration = None
        self.raw = None
        self.last_raw = None
        self.raw_count = self.raw_max_gap = 0
        self.save()

    def save(self):
        write_json(self.folder / "session.json", self.meta)

    def record_joints(self, stamp, motion):
        if self.raw is None:
            self.raw = (self.folder / "joints.jsonl").open("x", buffering=1)
        if self.last_raw is not None:
            gap = stamp - self.last_raw
            if gap <= 0 or gap > MAX_GAP_NS:
                raise RuntimeError("Non-monotonic or interrupted joint feedback")
            self.raw_max_gap = max(self.raw_max_gap, gap)
        self.raw.write(json.dumps({"joint_ns": stamp, **motion}, allow_nan=False) + "\n")
        self.last_raw = stamp
        self.raw_count += 1

    def command(self, cmd, stamp_ns):
        if self.pending:
            raise ValueError("A mark is already waiting for a synchronized frame")
        if self.continuous:
            expected = "start" if self.stream is None else "finish"
            if expected == "finish":
                q = np.asarray(self.positions)
                if len(q) < 3 or np.ptp(q[:, :7], axis=0).max() < .01 or np.ptp(q[:, 7]) < .001:
                    raise ValueError("錄製中，尚未量到足夠的右臂與夾爪活動。請在三包放好退手後結束。")
        else:
            expected = NEXT[self.phase]
        if cmd and cmd != expected:
            raise ValueError(f"Expected {expected} (or Enter)")
        self.pending = (expected, stamp_ns)

    def begin(self):
        if self.stream is None:
            for view in VIEWS:
                for channel in ("rgb", "depth"):
                    (self.folder / view / channel).mkdir(parents=True)
            self.stream = (self.folder / "frames.jsonl").open("x", buffering=1)
        bag = None if self.continuous else self.meta["completed_bags"] + 1
        self.active = dict(id=len(self.meta["attempts"]) + 1, bag=bag,
                           status="incomplete", start_frame=self.meta["frames"], events=[], frames=0)
        self.meta["attempts"].append(self.active)
        self.start_tips = None
        self.positions = []
        self.save()

    def capture(self, stamps, motion, views):
        stamp = stamps["left_rgb_ns"]
        calibration = {v: views[v][2] for v in VIEWS}
        q = motion["q"]
        if self.calibration is None:
            self.calibration = calibration
            write_json(self.folder / "camera.json", calibration)
        elif self.calibration != calibration:
            raise RuntimeError("Camera calibration or optical frame changed")
        event = self.pending if self.pending and min(stamps.values()) >= self.pending[1] else None
        if event and event[0] == "start":
            self.begin()
        if self.stream is None or self.meta["completed_bags"] == 3:
            return None
        if self.previous_stamps and any(not 0 < stamps[k] - self.previous_stamps[k] <= MAX_GAP_NS
                                        for k in stamps):
            raise RuntimeError("Source timestamp reversed or exceeded the maximum frame gap")
        self.meta["max_frame_skew_ns"] = max(self.meta["max_frame_skew_ns"], max(stamps.values()) - min(stamps.values()))
        if self.previous_stamps:
            self.meta["max_frame_gap_ns"] = max(self.meta["max_frame_gap_ns"], stamp - self.previous_stamps["left_rgb_ns"])
        index = self.meta["frames"]
        if event:
            self.phase = "continuous" if self.continuous else PHASES.get(event[0], self.phase)
        tips = np.array([motion["links_in_base"][TIP[side]][:3] for side in ("right", "left")])
        if self.active and self.start_tips is None:
            self.start_tips = tips
        dt = (stamps["joint_ns"] - self.previous_stamps["joint_ns"]) * 1e-9 if self.previous_stamps else None
        row = dict(frame=index, phase=self.phase if self.active else "between_bags",
                   attempt=self.active["id"] if self.active else None, bag=self.active["bag"] if self.active else None,
                   stamps=stamps, **motion, dt_s=dt, views={},
                   tip_displacement_from_start_m=(tips - self.start_tips).tolist() if self.active else None,
                   tip_velocity_base_m_s=((tips - self.previous_tips) / dt).tolist() if dt else None,
                   velocity_from_positions=((np.asarray(q) - self.previous_q) / dt).tolist() if dt else None)
        self.previous_q = np.array(q)
        self.previous_tips = tips
        self.previous_stamps = stamps
        for view in VIEWS:
            bgr, depth, _ = views[view]
            files = dict(rgb=f"{view}/rgb/{index:06d}.jpg", depth=f"{view}/depth/{index:06d}.png")
            if not cv2.imwrite(str(self.folder / files["rgb"]), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Failed to write {view} RGB")
            if not cv2.imwrite(str(self.folder / files["depth"]), depth, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Failed to write {view} depth")
            row["views"][view] = files
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.meta["frames"] += 1
        if self.active:
            self.active["frames"] += 1
            self.positions.append(q[:8])
        if not event:
            return None
        key, requested = event
        self.active["events"].append(dict(mark=key, operator_ns=requested, frame=index, image_ns=stamp, joint_ns=stamps["joint_ns"]))
        self.pending = None
        if key == "finish" and self.continuous:
            q = np.asarray(self.positions)
            self.active.update(status="recorded", end_frame=index, observed=dict(
                    arm_span_rad=float(np.ptp(q[:, :7], axis=0).max()),
                    finger_span_m=float(np.ptp(q[:, 7]))))
            self.meta["completed_bags"] = self.meta["target_bags"]
            self.active = None
            self.save()
        elif key == "done":
            self.finish()
        else:
            self.save()
        return key

    def finish(self):
        q = np.asarray(self.positions)
        start = self.active["start_frame"]
        _, grasp, place, done = [e["frame"] - start for e in self.active["events"]]
        fingers = q[:, 7]
        # Magnitudes exclude a stationary encoder or button-only demonstration.
        closure = float(max(fingers[:grasp + 1]) - fingers[grasp])
        reopening = float(fingers[place] - fingers[grasp])
        travel = float(np.ptp(q[:, :7], axis=0).max())
        self.active["observed"] = dict(closure_m=closure, reopening_m=reopening, arm_span_rad=travel)
        adequate = min(grasp, place - grasp, done - place) >= 2 and min(closure, reopening) >= .001 and travel >= .01
        if not adequate:
            self.reject("Too few frames or too little measured right-arm/gripper motion")
            return
        self.active.update(status="accepted", end_frame=self.meta["frames"] - 1)
        self.active = None
        self.meta["completed_bags"] += 1
        self.phase = "waiting"
        self.save()

    def reject(self, reason):
        self.pending = None
        if self.active:
            self.active.update(status="rejected", reason=reason, end_frame=self.meta["frames"] - 1)
            self.active = None
        self.phase = "waiting"
        self.save()

    def close(self, reason=None):
        if self.raw is not None:
            self.raw.close()
            self.raw = None
            self.meta.update(raw_joint_messages=self.raw_count, max_raw_joint_gap_ns=self.raw_max_gap)
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if reason is None:
            if self.meta["completed_bags"] != 3 or not self.raw_count:
                raise RuntimeError("Incomplete capture")
            self.meta["status"] = "complete"
        else:
            self.meta["stop_reason"] = reason
        self.save()


def accepted_bags(folder):
    """Yield only complete episodes from a successful three-bag session."""
    meta = json.loads((folder / "session.json").read_text())
    accepted = [a for a in meta["attempts"] if a["status"] == "accepted"]
    if (meta["version"] != 2 or meta["status"] != "complete" or meta["joint_names"] != JOINTS
            or [a["bag"] for a in accepted] != [1, 2, 3]):
        raise ValueError("A complete recorded session with three accepted bags is required")
    with (folder / "frames.jsonl").open() as stream:
        cursor = 0
        for attempt in accepted:
            rows = []
            start, end = attempt["start_frame"], attempt["end_frame"]
            if start < cursor or end < start:
                raise ValueError("Overlapping or invalid bag boundaries")
            while cursor <= end:
                line = stream.readline()
                if not line:
                    raise ValueError("Truncated frame timeline")
                row = json.loads(line)
                if row["frame"] != cursor:
                    raise ValueError("Discontinuous frame index")
                if cursor >= start:
                    if row["attempt"] != attempt["id"] or row["bag"] != attempt["bag"]:
                        raise ValueError("Unexpected bag or attempt in the timeline")
                    rows.append(row)
                cursor += 1
            if len(rows) != attempt["frames"]:
                raise ValueError("Incomplete bag in the frame timeline")
            yield attempt, folder, rows


def continuous_episode(folder, meta):
    """Read an operator-delimited whole episode, including the travel between packages."""
    if (meta.get("version") != 3 or meta.get("recording_layout") != "continuous_three_bags"
            or meta["status"] != "complete" or meta["joint_names"] != JOINTS or meta["completed_bags"] != 3
            or len(meta["attempts"]) != 1):
        raise ValueError("A complete continuous three-bag recording is required")
    episode, = meta["attempts"]
    with (folder / "frames.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) < 3 or len(rows) != meta["frames"] or len(rows) != episode["frames"]
            or episode["status"] != "recorded" or episode["start_frame"] != 0
            or episode["end_frame"] != len(rows) - 1
            or [(e["mark"], e["frame"]) for e in episode["events"]] != [("start", 0), ("finish", len(rows)-1)]
            or any(r["frame"] != i or r["phase"] != "continuous" or r["bag"] is not None
                   or r["attempt"] != episode["id"] for i, r in enumerate(rows))):
        raise ValueError("Incomplete or inconsistent continuous timeline")
    return episode, folder, rows


def training_pairs(folder):
    """Yield synchronized two-view observations and next measured right-arm/gripper targets."""
    meta = json.loads((folder / "session.json").read_text())
    if meta.get("version") == 3:
        sequence = continuous_episode(folder, meta)
        observed = sequence[0]["observed"]
        if observed["arm_span_rad"] < .01 or observed["finger_span_m"] < .001:
            raise ValueError("Insufficient measured right-arm or gripper activity for training")
        episodes = [sequence]
    else:
        episodes = accepted_bags(folder)
    for attempt, path, rows in episodes:
        for row, nxt in zip(rows, rows[1:]):
            dt = nxt["stamps"]["joint_ns"] - row["stamps"]["joint_ns"]
            if not 0 < dt <= MAX_GAP_NS:
                raise ValueError(f"Invalid frame interval in {path}")
            yield dict(views={v: {k: path / f for k, f in row["views"][v].items()} for v in VIEWS},
                       q=np.asarray(row["q"]), velocity=row["velocity"], effort=row["effort"],
                       links_in_base=row["links_in_base"], right_tip_in_left_tip=row["right_tip_in_left_tip"],
                       action_next_right_q=np.asarray(nxt["q"][:8]), dt_s=dt * 1e-9,
                       stamps=row["stamps"], bag=attempt["bag"], phase=row["phase"])


def tile(image, label, width=320, height=220):
    h, w = image.shape[:2]
    scale = min(width / w, (height - 26) / h)
    image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = np.zeros((height, width, 3), np.uint8)
    y, x = 26, (width - image.shape[1]) // 2
    canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
    cv2.putText(canvas, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, .50, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def review(folder):
    strips = []
    meta = json.loads((folder / "session.json").read_text())
    continuous = meta.get("version") == 3
    episodes = [continuous_episode(folder, meta)] if continuous else accepted_bags(folder)
    for attempt, path, rows in episodes:
        if continuous:
            start = rows[0]["stamps"]["joint_ns"]
            snapshots = [(i, f"{(rows[i]['stamps']['joint_ns'] - start) * 1e-9:.1f} s")
                         for i in np.linspace(0, len(rows)-1, 4, dtype=int)]
        else:
            snapshots = [(e["frame"] - attempt["start_frame"], f"Bag {attempt['bag']}  {e['mark']}")
                         for e in attempt["events"]]
        for view in VIEWS:
            tiles = []
            for index, caption in snapshots:
                row = rows[index]
                rgb = path / row["views"][view]["rgb"]
                image = cv2.imread(str(rgb))
                if image is None:
                    raise ValueError(f"Missing RGB: {rgb}")
                tiles.append(tile(image, f"{view}  {caption}"))
            strips.append(np.hstack(tiles))
        title = "Three-bag episode" if continuous else f"Bag {attempt['bag']}"
        print(f"{title}, {len(rows)} paired views, {attempt['observed']}")
    out = folder / "review.jpg"
    if not cv2.imwrite(str(out), np.vstack(strips)):
        raise OSError(f"Failed to write {out}")
    print(out)


def review_video(folder):
    """Replay the full two-camera timeline at wall-clock speed, including between-bag motion."""
    fps = 15
    temp = folder / f".review-{uuid4().hex}.mp4"
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 370))
    if not writer.isOpened():
        raise OSError("OpenCV could not open the MP4 writer")
    try:
        previous = None
        written = 0
        with (folder / "frames.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                stamp = row["stamps"]["left_rgb_ns"]
                if previous is None:
                    first = stamp
                elapsed = (stamp - first) * 1e-9
                frame_number = round(elapsed * fps)
                while written < frame_number:
                    writer.write(previous)
                    written += 1
                tiles = []
                for view in VIEWS:
                    path = folder / row["views"][view]["rgb"]
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f"Missing RGB: {path}")
                    tiles.append(tile(image, view, 480, 340))
                previous = cv2.copyMakeBorder(np.hstack(tiles), 0, 30, 0, 0, cv2.BORDER_CONSTANT)
                x, y, z = row["links_in_base"][TIP["right"]][:3]
                caption = (f"{elapsed:.2f}s   Bag {row['bag'] or '-'}  {row['phase']}   "
                           f"Right tip/base [m]  {x:.3f}  {y:.3f}  {z:.3f}    Finger {row['q'][7]*1000:.1f} mm")
                cv2.putText(previous, caption, (8, 360), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        if previous is None:
            raise ValueError("Empty recording")
        writer.write(previous)
        writer.release()
        out = folder / "review.mp4"
        temp.replace(out)
        print(out)
    finally:
        writer.release()
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View the four annotated moments for each accepted bag.")
    parser.add_argument("session", type=Path)
    parser.add_argument("--video", action="store_true", help="Also write the continuous dual-view MP4 with right-tip coordinates")
    args = parser.parse_args()
    review(args.session)
    if args.video:
        review_video(args.session)
