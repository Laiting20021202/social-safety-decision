"""Relay existing NUC colour and optional joint feedback. Never request depth or control."""

import json
import math
import os
import select
import struct
import sys
import threading
import time
from contextlib import ExitStack


def main():
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    from ros_domains import joint_subscription

    rclpy.init(args=[])
    node = rclpy.create_node(
        "single_pouch_color_monitor",
        enable_rosout=False,
        start_parameter_services=False,
    )
    last = [0.0, 0.0]
    stamps = [0, 0]
    cameras = ("camera1", "fixed_left")
    packet_lock = threading.Lock()

    def packet(i, ns, data):
        buf = memoryview(struct.pack("!BQI", i, ns, len(data)) + data)
        with packet_lock:
            while buf:
                count = out.write(buf)
                if not count:
                    raise BrokenPipeError
                buf = buf[count:]

    def send(i, msg):
        now = time.monotonic()
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if (
            msg.header.frame_id != cameras[i] + "_color_optical_frame"
            or ns <= stamps[i]
        ):
            return
        if (
            now - last[i] < (0.09 if i == 0 else 0.16)
            or not -60_000_000 <= time.time_ns() - ns <= 350_000_000
        ):
            return
        last[i] = now
        stamps[i] = ns
        data = bytes(msg.data)
        if len(data) < 4_000_000 and data.startswith(b"\xff\xd8"):
            packet(i, ns, data)

    last_joint = 0
    joint_node = None

    def joints(msg):
        nonlocal last_joint
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if joint_node is None or (
            ns - last_joint < 50_000_000
            or not -60_000_000 <= time.time_ns() - ns <= 350_000_000
        ):
            return
        if (
            len(msg.name) != 16
            or len(msg.position) != 16
            or not all(map(math.isfinite, msg.position))
        ):
            return
        owners = joint_node.get_publishers_info_by_topic("/joint_states")
        if len(owners) != 1 or (owners[0].node_name, owners[0].node_namespace) != (
            "joint_state_broadcaster",
            "/",
        ):
            return
        last_joint = ns
        packet(
            2,
            ns,
            json.dumps(dict(zip(msg.name, msg.position)), allow_nan=False).encode(),
        )

    for i, camera in enumerate(cameras):
        node.create_subscription(
            CompressedImage,
            "/camera/" + camera + "/color/image_raw/compressed",
            lambda msg, i=i: send(i, msg),
            qos_profile_sensor_data,
        )
    resources = ExitStack()
    try:
        if "--joints" in sys.argv:
            joint_node = resources.enter_context(joint_subscription(node, joints))
        # docker exec can outlive an SSH disconnect. Require a short local lease.
        heartbeat = time.monotonic()
        while rclpy.ok() and time.monotonic() - heartbeat < 5.0:
            if select.select([0], [], [], 0)[0]:
                if not os.read(0, 64):
                    break
                heartbeat = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        resources.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
