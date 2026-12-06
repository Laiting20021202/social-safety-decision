"""Read only existing NUC color topics. No depth, encoder access or ROS control."""

import os
import select
import struct
import sys
import time


def main():
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    rclpy.init()
    node = rclpy.create_node("single_pouch_color_monitor")
    last = [0.0, 0.0]
    stamps = [0, 0]
    cameras = ("camera1", "fixed_left")

    def send(i, msg):
        now = time.monotonic()
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if msg.header.frame_id != cameras[i] + "_color_optical_frame" or ns <= stamps[i]:
            return
        if now - last[i] < 0.16 or abs(time.time_ns() - ns) > 1_000_000_000:
            return
        last[i] = now
        stamps[i] = ns
        data = bytes(msg.data)
        if len(data) < 4_000_000 and data.startswith(b"\xff\xd8"):
            out.write(struct.pack("!BQI", i, ns, len(data)) + data)

    for i, camera in enumerate(cameras):
        node.create_subscription(
            CompressedImage,
            "/camera/" + camera + "/color/image_raw/compressed",
            lambda msg, i=i: send(i, msg),
            qos_profile_sensor_data,
        )
    try:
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
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
