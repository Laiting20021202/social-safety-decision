"""Thor perception and the OpenArm shoulder-view RViz on the workstation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import rclpy

from fixed_profile import CAMERAS, Profile
from hand_camera_source import view as camera_view
from hand_observe import calibrated, canonical


def prepare(profile):
    profile.serials = CAMERAS.copy()
    profile.calibration = calibrated(profile.mount, profile.urdf, cameras=profile.serials)
    camera_info = json.loads(profile.mount.read_text()).get("camera_info", {})
    if set(camera_info) != set(CAMERAS):
        raise ValueError("Save both calibrated CameraInfo entries in mount.json")
    if not np.allclose(profile.calibration[1], profile.request["chest"]["base_from_chest"], atol=1e-6, rtol=0):
        raise ValueError("Shelf survey and chest mount calibration differ")

    def matches_info(name, info):
        expected = camera_info[name]
        return ([info.width, info.height] == expected["size"]
                and info.distortion_model == expected["distortion_model"]
                and len(info.d) == len(expected["D"]) and len(expected["K"]) == 9
                and np.allclose(info.d, expected["D"], rtol=0, atol=1e-5)
                and np.allclose(info.k, expected["K"], rtol=0, atol=.05))

    def views(pair):
        if not all(matches_info(name, info) for name, (_, info) in zip(CAMERAS, pair, strict=True)):
            return None
        entries = [camera_view(name, rgb, info, serials=CAMERAS)
                   for name, (rgb, info) in zip(CAMERAS, pair, strict=True)]
        return [canonical(item, eye) for item, eye in zip(entries, ("chest", "wrist"), strict=True)]

    profile.matches_info = matches_info
    profile.views = views
    if not (profile.workcell / "reference.jpg").is_file():
        raise ValueError("Workcell needs the pouch print reference photograph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--check", action="store_true", help="Validate local inputs and exit")
    args = parser.parse_args()
    profile = Profile(args.profile, perception_only=True)
    prepare(profile)
    if args.check:
        print("New NUC perception profile inputs valid")
        return
    if os.getenv("OPENARM_GRASP_IO") == "isaac" or os.getenv("OPENARM_HAND_VOXEL_DISPLAY_ONLY") == "1":
        raise ValueError("Use real cameras and the full Thor stage E readout for the hardware test")
    os.environ["OPENARM_HAND_VOXEL_CHECKPOINT"] = str(profile.hand_checkpoint)
    os.environ["OPENARM_SHOULDER_VIEW"] = subprocess.check_output(
        [str(Path(__file__).with_name("shoulder_view") / "build.sh")], text=True).strip()
    from grasp_test import view

    cv2.setNumThreads(1)
    rclpy.init(domain_id=profile.control_domain)
    try:
        view(fixed=profile)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, KeyError) as exc:
        raise SystemExit(f"Perception stopped. {exc}") from exc
