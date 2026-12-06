"""Display the same Isaac exposure, reconstruction and validated path in RViz."""

import argparse
import json
import os
import subprocess
import sys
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

from live_view import Robot, decode_map
from map_viewer import cloud
from route_view import wireframe

from active.metric import bounds
from route import JOINTS, LEFT_FINGER, SHELF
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
        keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = {
            key: node.create_publisher(typ, f"{TOPIC}/{key}", keep)
            for key, typ in {
                "cloud": PointCloud2,
                "reference": PointCloud2,
                "routes": MarkerArray,
                "obstacles": MarkerArray,
                "status": MarkerArray,
                "camera": Image,
                "executed": MarkerArray,
            }.items()
        }
        with np.load(source / "anchor.npz") as anchor:
            self.rgb = anchor["rgb"]
            self.q = anchor["q"]
            v, u = np.indices(anchor["depth"].shape)
            rays = np.stack((u, v, np.ones_like(u)), 2) @ np.linalg.inv(anchor["K"]).T
            xyz = rays * anchor["depth"][:, :, None]
            xyz = xyz @ anchor["pose"][:3, :3].T + anchor["pose"][:3, 3]
            good = (anchor["depth"] > 0.16) & (anchor["depth"] < 1.25)
            self.pointmap = xyz[good][::5], self.rgb[good][::5]
        self.pointmap = self.workspace(*self.pointmap)
        self.reference = cloud(*self.pointmap)
        self.new_map = None
        self.map_seq = 0
        self.item = None
        self.nominal = None
        self.latest = {}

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
        q = self.q
        world_path = source / f"world-{seq:03d}.json"
        scene = json.loads(world_path.read_text()) if world_path.is_file() else None
        expected = 1_000_000_000 + round(item["tick"] * 1e9 / RATE)
        if scene is not None:
            if scene["stamp_ns"] != expected or scene["frame"] != BASE:
                raise ValueError("Decision and metric scene differ")
            packet = json.loads(sample.with_name(sample.name + "-map.json").read_text())
            xyz, rgb = decode_map(packet, expected)["surface"]
            xyz = self.camera[:3, 3] + (xyz - self.camera[:3, 3]) * scene["scale"]
            self.pointmap = self.workspace(xyz, rgb)
            self.map_seq = seq
            self.new_map = cloud(*self.pointmap)
        # The full checked/rejected sample is separate from the hardware state.
        candidate = self.tcp(
            np.c_[np.tile(q[:7], (len(path), 1)), path, np.full(len(path), q[15])]
        )
        self.item = item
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
        if scene:
            for i, (lo, hi) in enumerate(bounds(scene["boxes_mm"]), start=1):
                center, size = (lo + hi) / 2, hi - lo
                m = marker(Marker.LINE_LIST, 2 * i - 1, COLORS["box"])
                m.scale.x = 0.003
                m.points = [point(v) for v in wireframe([(center, size, np.eye(3))])]
                obstacles.append(m)
                dims = " x ".join(str(round(1000 * v)) for v in size)
                obstacles.append(
                    label(
                        2 * i,
                        f"{dims} mm",
                        [center[0], center[1], hi[2] + 0.012],
                        COLORS["box"],
                        0.012,
                    )
                )
        self.latest["obstacles"] = MarkerArray(markers=obstacles)
        display = f"{decision.upper()}    FRAME {seq:03d}"
        if scene is None and self.map_seq:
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
        self.latest["camera"] = panel(
            self.rgb, item, scene, self.map_seq, len(self.pointmap[0]), self.mode
        )
        for key, msg in self.latest.items():
            self.pub[key].publish(msg)
        if self.new_map is not None:
            self.pub["cloud"].publish(self.new_map)
        print(
            f"{decision.upper()} seq={seq} points={len(self.pointmap[0])} "
            f"current_boxes={len(scene['boxes_mm']) if scene else 0}",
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
    if not opts.topics_only:
        # cv2 wheels can export their own incompatible Qt plugin directory.
        env = os.environ.copy()
        env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        env.pop("QT_QPA_FONTDIR", None)
        window = subprocess.Popen(
            ["rviz2", "-d", str(Path(__file__).with_name("decision.rviz"))], env=env
        )
    seen = 0
    future = list(records(source)) if not opts.follow else []
    if opts.sample:
        future = [record for record in future if record["seq"] == opts.sample]
        if not future:
            raise ValueError(f"Exposure {opts.sample} unavailable")
    t0 = future[0]["tick"] if future else 0
    if future:
        view.update(future.pop(0))
    start = time.monotonic() + (2.5 if not opts.follow and not opts.sample else 0.0)
    offset, executed, measured_q = 0, [], None
    telemetry = source / "telemetry.jsonl"
    try:
        while rclpy.ok() and (window is None or window.poll() is None):
            if opts.follow:
                file = source / f"sample-{seen + 1:03d}.json"
                if file.is_file():
                    item = json.loads(file.read_text())
                    view.update(item)
                    seen += 1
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
                for next_offset, row in feedback(source, elapsed, offset):
                    offset = next_offset
                    measured_q = row["q"]
                    if row["phase"] == "carry":
                        executed.append(view.tcp([measured_q])[0])
                if len(executed) != length:
                    view.pub["executed"].publish(
                        MarkerArray(markers=[line(1, executed, "executed", 0.003)])
                    )
            view.tick(measured_q)
            rclpy.spin_once(node, timeout_sec=0.075)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if window is not None and window.poll() is None:
            window.terminate()
            window.wait(timeout=4)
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
