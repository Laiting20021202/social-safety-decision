"""Collect passive stationary RGB views from the existing ROS feedback stream."""

import base64
import shutil
import tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from capture import CAMERAS, PAIR_NS
from geometry import at_exposure, same_wrist_pose

from route import JOINTS, LEFT_FINGER


def capture(rows):
    """Bracket both exposures with distinct real JointState messages."""
    if len(rows) != 5 or any(not row.get("joints") for row in rows):
        raise ValueError("Missing stationary joint samples")
    for row in rows:
        if [(v["topic_camera"], v["serial"]) for v in row["views"]] != list(
            CAMERAS.items()
        ):
            raise ValueError("Wrong camera pair")
        stamps = [v["stamp_ns"] for v in row["views"]]
        if (
            abs(stamps[0] - stamps[1]) > PAIR_NS
            or not 0 <= row["nuc_now_ns"] - min(stamps) <= 220_000_000
        ):
            raise ValueError("Stale or skewed pair")
        if len(row["joints"]) != 2 or any(
            abs(t - stamp) > 25_000_000 for (t, _), stamp in zip(row["joints"], stamps)
        ):
            raise ValueError("Unmatched feedback")
    times = [v["stamp_ns"] for v in rows[1]["views"]]
    samples = sorted((int(t), q) for row in rows for t, q in row["joints"])
    q = np.array([v for _, v in samples], float)
    names = np.asarray((*JOINTS, LEFT_FINGER))
    if (
        q.shape != (10, 16)
        or not np.isfinite(q).all()
        or np.any(
            np.ptp(q, axis=0) > [0.0005 if "finger" in n else 0.006 for n in names]
        )
    ):
        raise ValueError("Moving or invalid feedback")
    left = [s for s in samples if s[0] <= min(times)]
    right = [s for s in samples if s[0] >= max(times)]
    if not left or not right:
        raise ValueError("Missing feedback bracket")
    before, after = [
        np.column_stack((np.full(16, t), v)) for t, v in (left[-1], right[0])
    ]
    for stamp in times:
        at_exposure(names, before, after, stamp)
    data = {"names": names, "before": before, "after": after}
    for i, name in enumerate(CAMERAS):
        group = [row["views"][i] for row in rows[1:]]
        v = group[0]
        if any(
            any(
                w[k] != v[k] for k in ("K", "D", "size", "distortion_model", "frame_id")
            )
            or abs(w["info_stamp_ns"] - w["stamp_ns"]) > 25_000_000
            for w in group
        ):
            raise ValueError("Changed CameraInfo")
        images = [
            np.frombuffer(base64.b64decode(w["jpeg_b64"], validate=True), "u1")
            for w in group
        ]
        fields = {
            "serial": v["serial"],
            "stamps": [v["stamp_ns"], v["info_stamp_ns"]],
            "size": v["size"][::-1],
            "K": np.reshape(v["K"], (3, 3)),
            "D": v["D"],
            "model": v["distortion_model"],
            "jpeg": images[0],
            "rgb_ns": [w["stamp_ns"] for w in group[1:]],
        }
        fields.update({f"rgb_{j}": im for j, im in enumerate(images[1:])})
        data.update({name + "_" + key: value for key, value in fields.items()})
    return data


def collect(root, xml, stream, record):
    """Save only views passing the same validation as mount-rgb --collect."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    window, found, seen = deque(maxlen=5), [], []
    last_error = ""
    for row in stream:
        window.append(row)
        if len(window) < 5:
            continue
        try:
            data = capture(list(window))
            if any(np.max(abs(data["before"][:7, 1] - q)) < 0.02 for q in found):
                continue
            with tempfile.TemporaryDirectory(dir=root) as temp:
                folder = Path(temp) / "sample"
                folder.mkdir()
                shutil.copyfile(xml, folder / "native.urdf")
                np.savez(folder / "data.npz", **data)
                result = record(folder)
                if any(same_wrist_pose(result["h"], h) for h in seen):
                    continue
                seen.append(result["h"])
                dest = root / f"pose-{result['stamp']}"
                folder.rename(dest)
                found.append(data["before"][:7, 1])
                print("RGB_POSE", dest, "inliers", len(result["a"]), flush=True)
                if len(found) >= 12:
                    break
        except (ValueError, cv2.error) as exc:
            last_error = str(exc)
    if not found:
        print("尚無合格的靜止共視姿勢。", last_error or "等待關節回授")
    return len(found)


class Recorder:
    """A slow disk or feature match drops a sample, never blocks hand checks."""

    def __init__(self, folder):
        import queue
        import threading

        self.folder = folder
        self.queue = queue.Queue(maxsize=8)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def offer(self, raw):
        import queue

        try:
            self.queue.put_nowait(raw)
        except queue.Full:
            pass

    def run(self):
        from rgb_mount import record

        collect(
            self.folder / "rgb-poses",
            self.folder / "native.urdf",
            iter(self.queue.get, None),
            record,
        )
