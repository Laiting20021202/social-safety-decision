"""Domain-188 observer. No publishers on the robot graph and no control API."""

import base64
import json
import os
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import station
from scipy.spatial.transform import Rotation

from kinematics import Model
from route import JOINTS, LEFT_FINGER

BASE = "openarm_body_link0"
GRID = (48, 64, 32)
CLOUDS = ("surface", "fixtures", "pouches")
FRESH_MAP_S = 1.0


def unpack(value, limit):
    decoder = zlib.decompressobj()
    data = decoder.decompress(base64.b64decode(value, validate=True), limit + 1)
    if not decoder.eof or decoder.unused_data or len(data) > limit:
        raise ValueError("invalid live map")
    return data


def decode_map(item, stamp):
    if item["stamp_ns"] != stamp:
        raise ValueError("wrong inference frame")
    xyz = np.frombuffer(unpack(item["xyz_mm"], 19200 * 6), "<i2").reshape(-1, 3) * 0.001
    rgb = np.frombuffer(unpack(item["rgb"], 19200 * 3), "u1").reshape(-1, 3)
    labels = np.frombuffer(unpack(item["labels"], int(np.prod(GRID))), "u1").reshape(
        GRID
    )
    if (
        not len(xyz)
        or xyz.shape != rgb.shape
        or labels.max() > 2
        or np.abs(xyz).max() > 1.5
    ):
        raise ValueError("invalid pointmap")
    result = {"surface": (xyz, rgb)}
    for i, key in enumerate(CLOUDS[1:], 1):
        result[key] = (
            np.array([0.10, -0.44, 0.08]) + (np.argwhere(labels == i) + 0.5) * 0.0125,
            None,
        )
    return result


class OnlineMap:
    """At most one pending inference. Old images never form a FIFO."""

    def __init__(self, folder, frames):
        self.latest = self.process = None
        self.status = "GPU starting"
        self.closed = threading.Event()
        self.thread = threading.Thread(
            target=self.run, args=(folder, frames), daemon=True
        )
        self.thread.start()

    def run(self, folder, frames):
        try:
            cmd = [*station.gpu_command(folder), "-i", station.IMAGE, "--stream"]
            if self.closed.is_set():
                return
            with subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as p:
                self.process = p
                for line in p.stdout:
                    if line.startswith(b"TEMPORAL_ANCHOR "):
                        print(line.decode().strip(), flush=True)
                    if line.strip() == b"TEMPORAL_READY":
                        break
                else:
                    raise RuntimeError("GPU startup failed")
                self.status = "Waiting for chest RGB"
                stamp = 0
                while not self.closed.is_set():
                    frame = frames[0]
                    if (
                        frame is None
                        or frame[1] <= stamp
                        or time.monotonic() - frame[0] > 0.35
                    ):
                        self.closed.wait(0.02)
                        continue
                    arrival, stamp, _, packet = frame
                    p.stdin.write(struct.pack("!QI", stamp, len(packet)) + packet)
                    p.stdin.flush()
                    for line in p.stdout:
                        if line.startswith(b"TEMPORAL_LIVE "):
                            item = json.loads(line[14:])
                            result = decode_map(item, stamp)
                            self.latest = (arrival, stamp, result, item["ms"])
                            break
                    else:
                        raise RuntimeError("GPU stream ended")
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            zlib.error,
        ) as exc:
            if not self.closed.is_set():
                self.status = "GPU error"
                print("Live reconstruction unavailable:", repr(exc), flush=True)

    def fresh(self):
        state = self.latest
        if state is not None and 0 <= time.monotonic() - state[0] < FRESH_MAP_S:
            return state
        return None

    def close(self):
        self.closed.set()
        self.thread.join(timeout=1)
        if (
            self.thread.is_alive()
            and self.process is not None
            and self.process.poll() is None
        ):
            self.process.terminate()


def positions(values):
    if (
        not isinstance(values, dict)
        or set(values) != {*JOINTS, LEFT_FINGER}
        or not all(type(x) in (int, float) and np.isfinite(x) for x in values.values())
    ):
        raise ValueError("incomplete or invalid joint feedback")
    return values


def description(folder):
    root = ET.fromstring((folder / "native.urdf").read_text())
    assets = Path(
        os.environ.get(
            "OPENARM_DESCRIPTION_ROOT",
            station.ROOT / ".openarm-vendor/nuc-v10-description",
        )
    ).resolve()
    if not assets.is_dir():
        from ament_index_python.packages import get_package_share_directory

        assets = Path(get_package_share_directory("openarm_description")).resolve()
    for node in list(root):
        if node.tag not in ("link", "joint", "material"):
            root.remove(node)
        elif node.tag == "link":
            # This copy is visual only. The native finger inertias are not
            # valid equivalent boxes for RViz's optional inertia display.
            for inertia in node.findall("inertial"):
                node.remove(inertia)
    prefix = "package://openarm_description/"
    for mesh in root.iter("mesh"):
        name = mesh.attrib["filename"]
        path = (assets / name.removeprefix(prefix)).resolve()
        if (
            not name.startswith(prefix)
            or not path.is_relative_to(assets)
            or not path.is_file()
        ):
            raise ValueError(f"missing or invalid mesh {name}")
        mesh.set("filename", path.as_uri())
    return ET.tostring(root, encoding="unicode")


class Robot:
    def __init__(self, node, folder, req):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        from tf2_ros import TransformBroadcaster

        xml = description(folder)
        self.model = Model(xml)
        self.angles = positions(req.get("measured_joints", req["joints"]))
        self.source = "t0 pose"
        self.stamp = 0
        self.tf = TransformBroadcaster(node)
        self.pub = node.create_publisher(
            String,
            "/robot_description",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.pub.publish(String(data=xml))
        print("OpenArm model", len(self.model.visuals), "visual meshes", flush=True)

    def update(self, frame, now):
        from geometry_msgs.msg import TransformStamped

        if frame and time.monotonic() - frame[0] < 0.35:
            self.source = "live joints"
            self.angles, self.stamp = frame[2], frame[1]
        elif self.stamp:
            self.source = "STALE joints / last pose"
        # A stale pose remains visible only as a labelled reference. All TF
        # lives on the viewer's loopback graph; never emit joint commands.
        links = self.model.frames(self.angles)
        base = np.linalg.inv(links[BASE])
        transforms = []
        for link, pose in links.items():
            if link == BASE:
                continue
            rel = base @ pose
            msg = TransformStamped()
            msg.header.stamp = now
            msg.header.frame_id = BASE
            msg.child_frame_id = link
            t = msg.transform.translation
            t.x, t.y, t.z = map(float, rel[:3, 3])
            r = msg.transform.rotation
            r.x, r.y, r.z, r.w = map(float, Rotation.from_matrix(rel[:3, :3]).as_quat())
            transforms.append(msg)
        self.tf.sendTransform(transforms)
        return self.source
