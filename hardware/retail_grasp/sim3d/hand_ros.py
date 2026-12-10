"""Isolated Humble sensor and decision transport for the Isaac hand-route study."""

import hashlib
import json
import os
import time
from functools import partial

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import Header, String

from route import JOINTS, LEFT_FINGER

CAMERAS = ("camera1", "fixed_left")
NAMES = [*JOINTS, LEFT_FINGER]
CHANNELS = {"/joint_states": JointState}
for camera in CAMERAS:
    CHANNELS[f"/camera/{camera}/color/image_raw/compressed"] = CompressedImage
    CHANNELS[f"/camera/{camera}/color/camera_info"] = CameraInfo
DECISION = "/openarm_sim/hand_decision"


class HandROS:
    def __init__(self, *, plant):
        if (
            os.environ.get("ROS_DOMAIN_ID") != "197"
            or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
        ):
            raise RuntimeError("Isaac hand study requires localhost domain 197")
        rclpy.init()
        self.node = rclpy.create_node(
            "isaac_hand_sensors" if plant else "openarm_hand_policy"
        )
        self.received = {}
        send, receive = (
            (CHANNELS, {DECISION: String}) if plant else ({DECISION: String}, CHANNELS)
        )
        self.pub = {
            key: self.node.create_publisher(kind, key, 2) for key, kind in send.items()
        }
        for key, kind in receive.items():
            self.node.create_subscription(kind, key, partial(self.receive, key), 2)

    def receive(self, key, message):
        self.received[key] = message

    def wait(self, condition, timeout=15):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"ROS sensor/decision timeout: {list(self.received)}"
                )
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def expose(self, packet, q):
        self.wait(lambda: all(p.get_subscription_count() for p in self.pub.values()))
        sec, ns = divmod(int(packet["camera_stamps_ns"][0]), 10**9)
        stamp = Time(sec=sec, nanosec=ns)
        self.pub["/joint_states"].publish(
            JointState(header=Header(stamp=stamp), name=NAMES, position=q.tolist())
        )
        for camera, key, name in zip(
            CAMERAS, ("rgb", "wrist_rgb"), ("chest", "wrist"), strict=True
        ):
            rgb = packet[key]
            ok, jpeg = cv2.imencode(
                ".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]
            )
            if not ok:
                raise RuntimeError("Isaac JPEG encode failed")
            header = Header(stamp=stamp, frame_id=camera + "_color_optical_frame")
            prefix = f"/camera/{camera}/color/"
            self.pub[prefix + "camera_info"].publish(
                CameraInfo(
                    header=header,
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                    k=packet[name + "_K"].astype(float).ravel().tolist(),
                    distortion_model="plumb_bob",
                    d=[0.0] * 5,
                )
            )
            self.pub[prefix + "image_raw/compressed"].publish(
                CompressedImage(header=header, format="jpeg", data=jpeg.tobytes())
            )

    def sensors(self, sample):
        self.wait(lambda: CHANNELS.keys() <= self.received.keys())
        data, self.received = self.received, {}
        stamp = int(sample["camera_stamps_ns"][0])
        for message in data.values():
            t = message.header.stamp
            if t.sec * 10**9 + t.nanosec != stamp:
                raise ValueError("Mixed ROS exposures")
        state = data["/joint_states"]
        q = np.asarray(state.position)
        if list(state.name) != NAMES or not np.array_equal(q, sample["q"]):
            raise ValueError("Joint feedback differs from exposure")
        views = []
        for camera, name in zip(CAMERAS, ("chest", "wrist"), strict=True):
            prefix = f"/camera/{camera}/color/"
            info = data[prefix + "camera_info"]
            image = data[prefix + "image_raw/compressed"]
            jpeg = bytes(image.data)
            K = np.asarray(info.k).reshape(3, 3)
            if (
                image.header != info.header
                or info.header.frame_id != camera + "_color_optical_frame"
                or not np.array_equal(K, sample[name + "_K"])
            ):
                raise ValueError("Invalid ROS camera identity or intrinsics")
            views.append(
                dict(
                    camera_id=name,
                    stamp_ns=stamp,
                    K=K,
                    jpeg=jpeg,
                    rgb_sha256=hashlib.sha256(jpeg).hexdigest(),
                    base_from_optical=sample[name + "_pose"],
                )
            )
        return views, q

    def respond(self, result):
        self.pub[DECISION].publish(String(data=json.dumps(result, allow_nan=False)))

    def decision(self):
        self.wait(lambda: DECISION in self.received, timeout=90)
        return json.loads(self.received.pop(DECISION).data)
