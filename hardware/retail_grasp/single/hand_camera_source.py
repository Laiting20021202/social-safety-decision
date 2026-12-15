"""Read-only camera/encoder topic source inside the NUC's openarm-dev container."""

import base64
import json
import sys
import time
from collections import deque
from itertools import product

import message_filters
import rclpy
from capture import CAMERAS, INFO, PAIR_NS, RGB, check_owner, ns
from chest_depth import camera_owner
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
from ros_domains import joint_subscription

from route import JOINTS, LEFT_FINGER


def view(name, rgb, info, *, serials=CAMERAS):
    expected = name + "_color_optical_frame"
    if rgb.header.frame_id != expected or info.header.frame_id != expected:
        raise ValueError(f"Wrong optical frame for {name}")
    if not 0 < len(rgb.data) <= 2_000_000 or "jpeg" not in rgb.format.lower():
        raise ValueError(f"Unexpected RGB encoding for {name}")
    return {
        "topic_camera": name,
        "serial": serials[name],
        "stamp_ns": ns(rgb),
        "info_stamp_ns": ns(info),
        "frame_id": expected,
        "jpeg_b64": base64.b64encode(rgb.data).decode(),
        "size": [info.width, info.height],
        "K": list(info.k),
        "D": list(info.d),
        "distortion_model": info.distortion_model,
    }


class Source:
    def __init__(self, node):
        self.node = node
        self.cameras = tuple(CAMERAS)
        self.launches = {
            name: camera_owner(name, serial) for name, serial in CAMERAS.items()
        }
        if not all(self.launches.values()):
            raise RuntimeError("Both serial-verified camera publishers must be running")
        self.pairs = {name: deque(maxlen=8) for name in self.cameras}
        self.latest = (0, 0)
        self.joints = deque(maxlen=30)
        self.joint_node = None
        self.endpoint_ids = None
        self.subscribers = []
        self.syncs = []
        for name in self.cameras:
            subs = [
                message_filters.Subscriber(
                    node,
                    typ,
                    f"/camera/{name}{suffix}",
                    qos_profile=qos_profile_sensor_data,
                )
                for suffix, typ in ((RGB, CompressedImage), (INFO, CameraInfo))
            ]
            self.subscribers.extend(subs)
            sync = message_filters.ApproximateTimeSynchronizer(subs, 10, 0.025)
            sync.registerCallback(lambda *msgs, key=name: self.pairs[key].append(msgs))
            self.syncs.append(sync)
    def on_joints(self, msg):
        if len(msg.name) != len(set(msg.name)) or len(msg.name) != len(msg.position):
            return
        positions = dict(zip(msg.name, msg.position))
        names = (*JOINTS, LEFT_FINGER)
        if all(n in positions for n in names):
            self.joints.append((ns(msg), [positions[n] for n in names]))

    def next_pair(self):
        requested = time.time_ns()
        deadline = time.monotonic() + 7.0
        # Keep only fresh frames after this request. GPU latency cannot form an image queue.
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.04)
            now = time.time_ns()
            candidates = []
            for pair in product(*(self.pairs[name] for name in self.cameras)):
                stamps = tuple(ns(rgb) for rgb, _ in pair)
                if (
                    abs(stamps[0] - stamps[1]) <= PAIR_NS
                    and all(
                        stamp > max(last, requested)
                        for stamp, last in zip(stamps, self.latest)
                    )
                    and all(0 <= now - stamp <= 220_000_000 for stamp in stamps)
                ):
                    candidates.append((stamps, pair))
            if candidates:
                stamps, pair = max(candidates, key=lambda x: min(x[0]))
                # DDS can deliver an image before graph discovery completes.
                # Discard those startup frames, never accept an unknown owner.
                try:
                    owners = {
                        (name, suffix): check_owner(self.node, name, suffix)
                        for name in self.cameras
                        for suffix in (RGB, INFO)
                    }
                except RuntimeError:
                    if self.endpoint_ids is not None:
                        raise
                    for queue in self.pairs.values():
                        queue.clear()
                    continue
                if self.endpoint_ids is not None and owners != self.endpoint_ids:
                    raise RuntimeError("Camera publisher changed")
                self.endpoint_ids, self.latest = owners, stamps
                rows = [view(name, *msgs) for name, msgs in zip(self.cameras, pair)]
                joint_owners = self.joint_node.get_publishers_info_by_topic("/joint_states")
                joints = tuple(self.joints)
                nearest = [
                    min(joints, key=lambda row: abs(row[0] - stamp), default=None)
                    for stamp in stamps
                ]
                if (len(joint_owners) != 1
                    or (joint_owners[0].node_name, joint_owners[0].node_namespace)
                       != ("joint_state_broadcaster", "/")
                    or not all(
                    row is not None and abs(row[0] - stamp) <= 25_000_000
                    for row, stamp in zip(nearest, stamps)
                )):
                    nearest = None
                return {"views": rows, "joints": nearest, "nuc_now_ns": time.time_ns()}
        raise TimeoutError("Waiting for a fresh chest/wrist RGB and CameraInfo pair")


def main():
    # Keep diagnostics away from the framed stdout stream.
    import os

    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    rclpy.init(domain_id=4)
    node = Node("openarm_readonly_hand_pair")
    try:
        source = Source(node)
        with joint_subscription(node, source.on_joints) as joint_node:
            source.joint_node = joint_node
            print("READY", file=out, flush=True)
            while sys.stdin.readline() == "NEXT\n":
                print(json.dumps(source.next_pair(), allow_nan=False), file=out, flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
