"""Display the same Isaac exposure, reconstruction and validated path in RViz."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

RETAIL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RETAIL), str(RETAIL / "single")]

from active.metric import bounds
from live_view import Robot, decode_map
from map_audit import Audit, raster
from map_viewer import cloud
from route import JOINTS, LEFT_FINGER, SHELF
from route_view import wireframe
from trajectory_profile import Profile

BASE = "openarm_body_link0"
TOPIC = "/openarm_sim"
RATE = 120
COLORS = {
    "dim": (0.53, 0.6, 0.72, 1.0),
    "blocked": (1.0, 0.26, 0.22, 1.0),
    "clear": (0.24, 1.0, 0.58, 1.0),
    "alternative": (0.15, 0.83, 1.0, 1.0),
    "box": (1.0, 0.67, 0.18, 1.0),
    "retained": (0.60, 0.65, 0.72, 0.40),
    "known": (0.27, 0.67, 1.0, 0.85),
    "executed": (0.89, 0.48, 1.0, 1.0),
}


def point(v):
    return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def marker(kind, index, color):
    m = Marker(type=kind, id=index)
    m.header.frame_id = BASE
    m.pose.orientation.w = 1.0
    m.color.r, m.color.g, m.color.b, m.color.a = color
    return m


def clear_markers():
    msg = marker(Marker.CUBE, 0, COLORS["dim"])
    msg.action = Marker.DELETEALL
    return msg


def label(index, text, location, color, size):
    m = marker(Marker.TEXT_VIEW_FACING, index, color)
    m.pose.position = point(location)
    m.scale.z, m.text = size, text
    return m


def line(index, xyz, name, width=0.005):
    m = marker(Marker.LINE_STRIP, index, COLORS[name])
    m.scale.x, m.points = width, [point(v) for v in xyz]
    return m


def panel(rgb, item, scene, map_age, points, mode):
    canvas = np.zeros((494, 640, 3), np.uint8)
    canvas[:360] = rgb[:, :, ::-1]
    canvas[360:] = (33, 30, 25)
    action = item["action"].upper()
    color = (95, 229, 132) if action == "PROCEED" else (87, 196, 255)
    clearance = f"{len(scene['boxes_mm'])} boxes" if scene else "scale unavailable"
    why = item.get("reason", f"MoveIt checked {item.get('checks', 0)} states")
    detail = (
        f"Cloud #{map_age:03d}, {points:,} points" if map_age else "t0 RGB-D reference"
    )
    rows = [
        (
            f"{action}   |   {mode}   |   exposure #{item['seq']:03d} / {item['tick'] / RATE:.2f} s",
            color,
        ),
        (
            f"{clearance}   |   {detail}   |   {item['response_ms']:.0f} ms processing",
            (235, 224, 210),
        ),
        (why[:91], (214, 218, 230)),
        (
            "Red blocked   |   Cyan detour   |   Green checked   |   Purple actual",
            (214, 218, 230),
        ),
    ]
    for i, (text, ink) in enumerate(rows):
        cv2.putText(
            canvas,
            text,
            (11, 388 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            ink,
            1,
            cv2.LINE_AA,
        )
    return Image(
        height=len(canvas), width=640, encoding="bgr8", step=1920, data=canvas.tobytes()
    )


class View:
    def __init__(self, node, source, mode):
        self.source, self.mode = source, mode
        self.node = node
        req = json.loads((source / "model/request.json").read_text())
        self.robot = Robot(node, source / "model", req)
        self.camera = np.asarray(req["chest"]["base_from_chest"])
        tag = source / "mode.txt"
        self.hand_view = None
        topics = {}
        if tag.is_file() and tag.read_text().strip() == "hand-route":
            from sim3d.hand_view import HandView
            from sim3d.hand_scene import HandScene, TOPICS, background

            topics = TOPICS
            self.hand_view = HandView()
            self.hand_scene = HandScene(source)
            self.picked_up = False
        self.dual = tag.is_file() and tag.read_text().strip() == "dual-audit"
        self.streaming = (
            tag.is_file() and tag.read_text().strip() in ("integrated", "dual-audit")
        ) or (source / "frames").is_dir()
        keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = {
            key: node.create_publisher(typ, topics.get(key, f"{TOPIC}/{key}"), keep)
            for key, typ in {
                "cloud": PointCloud2,
                "reference": PointCloud2,
                "routes": MarkerArray,
                "obstacles": MarkerArray,
                "status": MarkerArray,
                "camera": Image,
                "executed": MarkerArray,
                "model_chest": Image,
                "model_wrist": Image,
                "wrist": Image,
                "audit": PointCloud2,
            }.items()
        }
        with np.load(source / "anchor.npz") as anchor:
            self.audit = Audit(anchor)
            self.rgb = anchor["rgb"]
            self.q = anchor["q"]
            v, u = np.indices(anchor["depth"].shape)
            rays = np.stack((u, v, np.ones_like(u)), 2) @ np.linalg.inv(anchor["K"]).T
            xyz = rays * anchor["depth"][:, :, None]
            xyz = xyz @ anchor["pose"][:3, :3].T + anchor["pose"][:3, 3]
            good = (anchor["depth"] > 0.16) & (anchor["depth"] < 1.25)
            self.pointmap = xyz[good][::5], self.rgb[good][::5]
        self.pointmap = self.workspace(*self.pointmap)
        if self.hand_view:
            with np.load(source / "anchor.npz") as anchor:
                self.pointmap = background(anchor)
            self.background = self.pointmap
        self.reference = cloud(*self.pointmap)
        self.new_map = None
        self.map_seq = 0
        self.item = None
        self.nominal = None
        self.latest = {}
        self.latest_scene = None
        self.audit_result = []
        self.image_seq = 0

    @staticmethod
    def workspace(xyz, rgb):
        good = np.all(
            (xyz >= [-0.24, -0.52, -0.06]) & (xyz <= [0.87, 0.45, 0.83]), axis=1
        )
        return xyz[good], rgb[good]

    def tcp(self, joint_rows):
        xyz = []
        for q in joint_rows:
            frames = self.robot.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
            xyz.append(np.linalg.solve(frames[BASE], frames[SHELF["tip_link"]])[:3, 3])
        return np.asarray(xyz)

    def update(self, item):
        seq = item["seq"]
        source = self.source
        sample = source / f"sample-{seq:03d}"
        with np.load(sample.with_suffix(".npz")) as data:
            if int(data["seq"]) != seq or int(data["tick"]) != item["tick"]:
                raise ValueError("Decision and image exposure differ")
            self.q = data["q"]
            self.rgb = data["rgb"]
            path = data["path"]
            if self.hand_view:
                frames, points, colors, boxes = self.hand_view.update(
                    data, item, sample.with_name(sample.name + "-rgbd.npz")
                )
                if item["loaded"] and not self.picked_up:
                    from map_viewer import without_pickup
                    self.reference = cloud(*without_pickup(self.background))
                    self.picked_up = True
                aligned = self.hand_scene.read(seq)
                self.pointmap = aligned["surface"] if aligned is not None else (points[:0], colors[:0])
                from sim3d.hand_scene import paired_surface
                self.pointmap, surface = paired_surface(
                    sample.with_name(sample.name + "-rgbd.npz"), data,
                    self.pointmap, aligned.get("objects", []) if aligned else [],
                )
                self.map_seq = seq if len(self.pointmap[0]) else 0
                self.new_map = (None if aligned is None and not self.map_seq and (source / "last-map").exists()
                                else cloud(*self.pointmap))
                for key, frame in zip(("camera", "wrist"), frames, strict=True):
                    self.latest[key] = Image(
                        height=frame.shape[0], width=frame.shape[1], encoding="bgr8",
                        step=frame.shape[1] * 3, data=frame.tobytes()
                    )
                print("HAND_TRACKS", seq, boxes, flush=True)
        q = self.q
        world_path = source / f"world-{seq:03d}.json"
        scene = json.loads(world_path.read_text()) if world_path.is_file() else None
        expected = 1_000_000_000 + round(item["tick"] * 1e9 / RATE)
        saved_audit = source / "audit" / (sample.name + ".npz")
        reference = source / "reference.json"
        packet = None
        dual = source / (sample.name + "-dual.npz")
        if dual.is_file():
            if scene is None or scene["stamp_ns"] != expected or scene["frame"] != BASE:
                raise ValueError("Dual observation and metric scene differ")
            with np.load(dual) as data:
                show = data["shown"]
                self.pointmap = self.workspace(
                    data["xyz_base"][show], data["rgb"][show]
                )
            self.map_seq = seq
            self.new_map = cloud(*self.pointmap)
        elif not self.hand_view and (scene is not None or (saved_audit.is_file() and reference.is_file())):
            packet = json.loads(sample.with_name(sample.name + "-map.json").read_text())
        if scene is not None and packet is not None:
            if scene["stamp_ns"] != expected or scene["frame"] != BASE:
                raise ValueError("Decision and metric scene differ")
            xyz, rgb = decode_map(packet, expected)["surface"]
            xyz = self.camera[:3, 3] + (xyz - self.camera[:3, 3]) * scene["scale"]
            if self.audit is not None:
                if self.audit.K is None:
                    self.audit.prepare(json.loads(reference.read_text()))
                colors, _, estimate, _ = self.audit.estimate(
                    self.rgb, packet, scene["scale"]
                )
                xyz, rgb = raster(estimate, colors, self.audit.K, self.audit.pose)
            self.pointmap = self.workspace(xyz, rgb)
            self.map_seq = seq
            self.new_map = cloud(*self.pointmap)
        if self.audit and saved_audit.is_file() and packet:
            if self.audit.K is None:
                self.audit.prepare(json.loads(reference.read_text()))
            with np.load(saved_audit) as data:
                (xyz, colors), error = self.audit.compare(
                    self.rgb,
                    data["depth_mm"].astype("f4") * 0.001,
                    packet,
                    scene["scale"] if scene else 1.0,
                )
            self.pub["audit"].publish(cloud(*self.workspace(xyz, colors)))
            if scene:
                self.audit_result = error
                print("GEOMETRY_AUDIT", seq, json.dumps(error), flush=True)
        # The full checked/rejected sample is separate from the hardware state.
        candidate = self.tcp(
            np.c_[np.tile(q[:7], (len(path), 1)), path, np.full(len(path), q[15])]
        )
        self.item = item
        self.latest_scene = scene
        decision = item["action"]
        if self.nominal is None:
            saved = source / "carry-nominal.npz"
            if saved.is_file():
                with np.load(saved) as nominal:
                    self.nominal = nominal["tcp"]
            else:
                self.nominal = candidate
        routes = [clear_markers()]
        routes.append(line(1, self.nominal, "dim", 0.002))
        routes.append(
            line(2, candidate, "clear" if decision == "proceed" else "blocked")
        )
        if decision == "reroute":
            knots = np.asarray(item["path"])
            poses = np.tile(q[:15], (len(knots), 1))
            poses[:, 7:14] = knots
            if not item["loaded"]:
                poses[:, 14] = path[:, -1].max()
            profile = Profile(poses[0], poses[1:], stop_at_knots=True)
            dense = profile.curve(np.linspace(0.0, profile.duration, 81))
            revised = np.c_[dense, np.full(len(dense), q[15])]
            routes.append(line(3, self.tcp(revised), "alternative", 0.008))
        for index, (xyz, name, tone) in enumerate(
            ((candidate[0], "START", "dim"), (candidate[-1], "GOAL", "clear")), start=4
        ):
            routes.append(
                label(index, name, xyz + [0.0, 0.0, 0.022], COLORS[tone], 0.02)
            )
        self.latest["routes"] = MarkerArray(markers=routes)
        obstacles = [clear_markers()]
        if self.hand_view:
            from relative_boxes import draw

            observed = MarkerArray()
            draw(observed, surface)
            obstacles.extend(observed.markers)
        if scene:
            old_count = scene.get("retained_box_count", 0)
            live_count = len(scene["boxes_mm"]) - old_count
            known_count = scene["fixed_count"] + scene.get("known_object_count", 0)
            for i, (lo, hi) in enumerate(bounds(scene["boxes_mm"]), start=1):
                center, size = (lo + hi) / 2, hi - lo
                # Historical occupancy is still retained in the planning data.
                # Show it as uncertain history, not a current orange detection.
                tone = (
                    "retained"
                    if i > live_count
                    else "known"
                    if i <= known_count
                    else "box"
                )
                m = marker(Marker.LINE_LIST, 2 * i - 1, COLORS[tone])
                m.scale.x = 0.003
                m.points = [point(v) for v in wireframe([(center, size, np.eye(3))])]
                obstacles.append(m)
                dims = " x ".join(str(round(1000 * v)) for v in size)
                if i <= min(live_count, known_count + 6):
                    obstacles.append(
                        label(
                            2 * i,
                            f"{dims} mm",
                            [center[0], center[1], hi[2] + 0.012],
                            COLORS[tone],
                            0.012,
                        )
                    )
        self.latest["obstacles"] = MarkerArray(markers=obstacles)
        display = f"{decision.upper()}    FRAME {seq:03d}"
        if self.hand_view:
            display = f"{self.mode}  {decision.upper()}  #{seq}"
        elif self.streaming:
            display = "MONITOR " + display
        if self.dual and scene:
            old_count = scene.get("retained_box_count", 0)
            known_count = scene["fixed_count"] + scene.get("known_object_count", 0)
            display += f"\nBlue: {known_count} known | Orange: {len(scene['boxes_mm']) - old_count - known_count} current | Gray: {old_count} retained"
        if scene is None and self.map_seq and not self.hand_view:
            display += f"    LAST CLOUD {self.map_seq:03d}"
        tone = (
            "clear"
            if decision == "proceed"
            else "alternative"
            if decision == "reroute"
            else "blocked"
        )
        self.latest["status"] = MarkerArray(
            markers=[label(0, display, [0.29, -0.25, 0.78], COLORS[tone], 0.027)]
        )
        if not self.streaming and not self.hand_view:
            self.latest["camera"] = panel(
                self.rgb, item, scene, self.map_seq, len(self.pointmap[0]), self.mode
            )
        if self.dual:
            from sim3d.model_inputs import panels

            with np.load(sample.with_suffix(".npz")) as original:
                a, b = panels(original, item)
            for key, canvas in (("model_chest", a), ("model_wrist", b)):
                self.latest[key] = Image(
                    height=canvas.shape[0],
                    width=canvas.shape[1],
                    encoding="bgr8",
                    step=canvas.shape[1] * 3,
                    data=canvas.tobytes(),
                )
        for key, msg in self.latest.items():
            self.pub[key].publish(msg)
        if self.new_map is not None:
            self.pub["cloud"].publish(self.new_map)
        print(
            f"{decision.upper()} seq={seq} points={len(self.pointmap[0])} "
            f"current_boxes={len(scene['boxes_mm']) if scene else len(surface) if self.hand_view else 0}",
            flush=True,
        )

    def late_surface(self, seen):
        """Display a finished background inference without replaying any decision."""
        pointer = self.source / "last-map"
        if not self.hand_view or not pointer.is_file():
            return
        seq = int(pointer.read_text())
        if seq > seen or seq <= self.hand_scene.seq:
            return
        result = self.hand_scene.read(seq)
        if result is None:
            return
        from sim3d.hand_scene import paired_surface
        from relative_boxes import draw

        with np.load(self.source / f"sample-{seq:03d}.npz") as sample:
            surface, objects = paired_surface(
                self.source / f"sample-{seq:03d}-rgbd.npz", sample,
                result["surface"], result.get("objects", []),
            )
        age = time.monotonic() - result["arrival"]
        if not 0 <= age < 2.4:
            objects = []
        self.pub["cloud"].publish(cloud(*surface))
        markers = MarkerArray(markers=[clear_markers()])
        # Keep detections on their source exposure. A fresh image alone can
        # never make an older object valid for a controller.
        draw(markers, objects)
        for m in markers.markers[1:]:
            m.lifetime.nanosec = 500_000_000
        self.pub["obstacles"].publish(markers)
        print("RVIZ_MAP", seq, len(surface[0]), round(age, 3), flush=True)

    def images(self, row):
        from map_viewer import image_msg

        with np.load(self.source / row["image"]) as frame:
            if frame["tick"] != row["tick"]:
                raise ValueError("RViz image and joint feedback differ")
            left = cv2.imdecode(frame["wrist"], cv2.IMREAD_COLOR)
            chest = cv2.imdecode(frame["chest"], cv2.IMREAD_COLOR)
        t = row["tick"] / RATE
        context = f"Bag {row['bag']} / 3  |  {row['phase']}  |  {t:.2f} s"
        reading = self.item["action"].upper() if self.item else "MAP STARTING"
        if self.streaming and self.item:
            reading = "MONITOR " + reading
        stamp = f"  |  Map #{self.map_seq:03d}" if self.map_seq else ""
        self.pub["camera"].publish(image_msg(chest, f"{context}  |  {reading}{stamp}"))
        self.pub["wrist"].publish(image_msg(left, f"LEFT WRIST  |  {context}"))
        self.image_seq += 1
        if self.image_seq == 1 or self.image_seq % 25 == 0:
            print(
                "LIVE_IMAGES",
                self.image_seq,
                row["tick"],
                row["phase"],
                row["bag"],
                flush=True,
            )

    def tick(self, q=None):
        now = self.node.get_clock().now().to_msg()
        joints = dict(zip((*JOINTS, LEFT_FINGER), self.q if q is None else q))
        self.robot.update((time.monotonic(), 1, joints), now)
        if self.reference is not None:
            self.pub["reference"].publish(self.reference)
            self.reference = None


def feedback(folder, until, offset):
    with (folder / "telemetry.jsonl").open() as stream:
        stream.seek(offset)
        while row := stream.readline():
            if not row.endswith("\n"):
                break
            data = json.loads(row)
            if data["tick"] > until:
                break
            offset = stream.tell()
            yield offset, data


def records(source):
    paths = {
        int(file.stem[7:]): file
        for file in source.glob("sample-*.json")
        if file.stem[7:].isdigit()
    }
    for seq in sorted(paths):
        yield json.loads(paths[seq].read_text())


def run(opts):
    source = opts.folder
    for name in ("anchor.npz", "model/request.json"):
        while opts.follow and not (source / name).is_file():
            if (source / "finished").exists():
                raise ValueError(f"Capture ended before {name}")
            time.sleep(0.12)
    rclpy.init()
    node = rclpy.create_node("openarm_isaac_view")
    view = View(node, source, "LIVE" if opts.follow else "REPLAY")
    window = None
    config_dir = None
    if not opts.topics_only:
        # cv2 wheels can export their own incompatible Qt plugin directory.
        env = os.environ.copy()
        env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        env.pop("QT_QPA_FONTDIR", None)
        config = Path(__file__).with_name("decision.rviz")
        if not view.streaming or view.dual or view.hand_view:
            import yaml

            config_dir = tempfile.TemporaryDirectory(prefix="openarm-rviz-")
            layout = yaml.safe_load(config.read_text())
            displays = layout["Visualization Manager"]["Displays"]
            if not view.streaming and not view.hand_view:
                displays[:] = [
                    p for p in displays if p["Name"] != "Live left wrist RGB"
                ]
            if view.hand_view:
                displays[:] = [d for d in displays if not d["Name"].startswith("Actual model input")]
                from sim3d.hand_scene import configure
                configure(layout)
                layout["Panels"] = []
                layout["Visualization Manager"]["Views"]["Current"].update(
                    {"Yaw": 1.84, "Pitch": 0.71, "Distance": 1.18,
                     "Focal Point": {"X": 0.143, "Y": -0.06, "Z": 0.365}}
                )
                for display in displays:
                    if display["Name"].startswith("t0-anchored"):
                        display["Name"] = "Temporal MASt3R / current pointmap"
            if view.dual:
                displays[:] = [
                    p
                    for p in displays
                    if p["Name"]
                    not in ("Chest RGB and decision context", "Live left wrist RGB")
                ]
                for display in displays:
                    if display["Name"].startswith("Actual model input"):
                        display["Enabled"] = True
                    if display["Name"].startswith("t0-anchored Temporal surface"):
                        display["Name"] = "Dual MASt3R measured surface"
            config = Path(config_dir.name) / "decision.rviz"
            config.write_text(yaml.safe_dump(layout, sort_keys=False))
        window = subprocess.Popen(["rviz2", "-d", str(config)], env=env)
    seen = 0
    available = list(records(source))
    future = available if not opts.follow else []
    if opts.follow and available:
        active = available[-1]
        prior = next(
            (
                row
                for row in reversed(available[:-1])
                if (source / f"world-{row['seq']:03d}.json").is_file()
            ),
            None,
        )
        if (
            prior is not None
            and not (source / f"world-{active['seq']:03d}.json").is_file()
        ):
            view.update(prior)
        view.update(active)
        seen = active["seq"]
    if opts.sample:
        future = [record for record in future if record["seq"] == opts.sample]
        if not future:
            raise ValueError(f"Exposure {opts.sample} unavailable")
    t0 = future[0]["tick"] if future else 0
    if future:
        view.update(future.pop(0))
    start = time.monotonic() + (2.5 if not opts.follow and not opts.sample else 0.0)
    offset, executed, left_path, measured_q = 0, [], [], None
    telemetry = source / "telemetry.jsonl"
    try:
        if opts.sample and view.hand_view and telemetry.is_file():
            rows = [row for _, row in feedback(source, float("inf"), 0)]
            if len(rows) > 1:
                path = view.tcp([row["q"] for row in rows])
                split = sum(row["tick"] <= t0 for row in rows)
                markers = [line(1, path, "dim", .003)]
                if split > 1:
                    markers.append(line(2, path[:split], "alternative", .005))
                view.pub["executed"].publish(MarkerArray(markers=markers))
        elif opts.sample and view.streaming and telemetry.is_file():
            for _, row in feedback(source, t0, 0):
                if row["tick"] == t0 and "image" in row:
                    view.images(row)
        while rclpy.ok() and (window is None or window.poll() is None):
            if opts.follow:
                file = source / f"sample-{seen + 1:03d}.json"
                if file.is_file():
                    item = json.loads(file.read_text())
                    view.update(item)
                    seen += 1
                view.late_surface(seen)
            elif (
                future
                and (future[0]["tick"] - t0) / RATE / opts.rate
                <= time.monotonic() - start
            ):
                view.update(future.pop(0))
            if not opts.sample and telemetry.is_file() and time.monotonic() >= start:
                elapsed = (
                    float("inf")
                    if opts.follow
                    else t0 + (time.monotonic() - start) * RATE * opts.rate
                )
                length = len(executed)
                left_length = len(left_path)
                image_row = None
                for next_offset, row in feedback(source, elapsed, offset):
                    offset = next_offset
                    measured_q = row["q"]
                    if view.hand_view or row["phase"] == "carry":
                        executed.append(view.tcp([measured_q])[0])
                    if row["phase"].startswith("left_"):
                        frames = view.robot.model.frames(
                            dict(zip((*JOINTS, LEFT_FINGER), measured_q))
                        )
                        left_path.append(
                            np.linalg.solve(frames[BASE], frames["openarm_left_hand"])[
                                :3, 3
                            ]
                        )
                    if "image" in row:
                        image_row = row
                if image_row and not view.hand_view:
                    view.images(image_row)
                if len(executed) != length or len(left_path) != left_length:
                    view.pub["executed"].publish(
                        MarkerArray(
                            markers=[
                                line(i, trace, color, 0.003)
                                for i, trace, color in (
                                    (1, executed, "alternative" if view.hand_view else "executed"),
                                    (2, left_path, "alternative"),
                                )
                                if len(trace) > 1
                            ]
                        )
                    )
            view.tick(measured_q)
            rclpy.spin_once(node, timeout_sec=0.075)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if window is not None and window.poll() is None:
            window.terminate()
            window.wait(timeout=4)
        if config_dir is not None:
            config_dir.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--sample", type=int)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--topics-only", action="store_true")
    options = parser.parse_args()
    if not 0.1 <= options.rate <= 10.0:
        parser.error("--rate must be between 0.1 and 10")
    os.environ.setdefault("ROS_DOMAIN_ID", "198")
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    run(options)
