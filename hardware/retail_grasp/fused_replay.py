"""Replay recorded exposures into an isolated workstation ROS graph for the fused viewer."""

import argparse
import json
import os
import time
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Time
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.qos import qos_profile_sensor_data as qos
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import Header

from camera_registration import CAMERAS


def main(folder):
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "187":
        raise ValueError("replay requires the isolated localhost graph")
    rclpy.init()
    node = rclpy.create_node("recorded_rgbd_source")
    feeds = {}
    cams = json.loads((folder / "camera.json").read_text())
    meta = json.loads((folder / "session.json").read_text())
    names = meta["joint_names"]
    for c, (name, serial) in CAMERAS.items():
        if (
            meta["camera_serials_operator"][c] not in (None, serial)
            or cams[c]["frame_id"] != name + "_color_optical_frame"
            or meta["camera_mounts"][c] != ("chest" if c == "chest" else "fixed_left")
        ):
            raise ValueError("wrong recorded camera serial")
        feeds[c] = [
            node.create_publisher(cls, f"/camera/{name}/{suffix}", qos)
            for cls, suffix in (
                (CompressedImage, "color/image_raw/compressed"),
                (CompressedImage, "aligned_depth_to_color/image_raw/compressedDepth"),
                (CameraInfo, "color/camera_info"),
            )
        ]
    enc = node.create_publisher(JointState, "/cod_grasp/replay_encoders", qos)
    records = [json.loads(v) for v in (folder / "frames.jsonl").read_text().splitlines()]
    if not records:
        raise ValueError("empty demonstration")

    def stamp(t):
        sec, ns = divmod(t, 10**9)
        return Time(sec=sec, nanosec=ns)

    try:
        while rclpy.ok():
            offset = time.time_ns() - min(records[0]["stamps"].values()) + 100_000_000
            for row in records:
                ticks = row["stamps"]
                now = offset + max(ticks.values())
                wait = (now - time.time_ns()) * 1e-9
                if wait > 0.001:
                    time.sleep(wait)
                if wait < -0.12:
                    continue
                enc.publish(
                    JointState(
                        header=Header(stamp=stamp(ticks["joint_ns"] + offset)), name=names, position=row["q"]
                    )
                )
                for c, (name, _) in CAMERAS.items():

                    def hdr(key):
                        return Header(
                            stamp=stamp(ticks[c + "_" + key + "_ns"] + offset),
                            frame_id=name + "_color_optical_frame",
                        )

                    paths = row["views"][c]
                    channels = feeds[c]
                    channels[0].publish(
                        CompressedImage(
                            header=hdr("rgb"), format="jpeg", data=(folder / paths["rgb"]).read_bytes()
                        )
                    )
                    channels[1].publish(
                        CompressedImage(
                            header=hdr("depth"),
                            format="16UC1; compressedDepth png",
                            data=(folder / paths["depth"]).read_bytes(),
                        )
                    )
                    meta = cams[c]
                    channels[2].publish(
                        CameraInfo(
                            header=hdr("info"),
                            width=meta["width"],
                            height=meta["height"],
                            k=meta["k"],
                            d=meta["d"],
                        )
                    )
    except (KeyboardInterrupt, rclpy.exceptions.ROSInterruptException):
        pass
    except rclpy_implementation.RCLError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    main(p.parse_args().session)
