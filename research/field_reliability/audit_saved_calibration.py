"""Recheck saved physical RGB pairs against the proposed chest/wrist calibration."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hardware/retail_grasp"), str(ROOT / "hardware/retail_grasp/single"),
               str(ROOT / "hardware/hand_guided")]
from geometry import rigid, wrist_pose
from hand_observe import canonical
from kinematics import Model
from rgb_start import correspondences
from sim3d.stereo import RAW_HW, triangulate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "camera-info", "urdf", "captures", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    proposed = json.loads(args.calibration.read_text())
    info = json.loads(args.camera_info.read_text())
    model = Model(args.urdf.read_text())
    rows = []
    for index, sample in enumerate(json.loads((args.captures / "frames.json").read_text())):
        result = dict(index=index, accepted=False, stamps_ns=sample["stamps"], images_sha256=[])
        try:
            t0, t1, tq = sample["stamps"]
            timing_valid = abs(t0 - t1) <= 40_000_000 and max(abs(tq-t0), abs(tq-t1)) <= 25_000_000
            result["timing_valid"] = timing_valid
            if not timing_valid:
                result["failure"] = "Saved camera and encoder exposures do not align; geometry is diagnostic only"
            views = []
            for name, camera, stamp in zip(("camera1", "fixed_left"), ("chest", "wrist"), (t0, t1), strict=True):
                path = args.captures / f"{name}-{index}.jpg"
                result["images_sha256"].append(digest(path))
                view = canonical(dict(info[name], jpeg_b64=base64.b64encode(path.read_bytes()).decode(),
                                      stamp_ns=stamp), camera)
                views.append(view)
            poses = [rigid(proposed["base_from_chest"]),
                     wrist_pose(model, sample["q"], rigid(proposed["hand_from_wrist"]))]
            images = [cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), cv2.IMREAD_COLOR) for v in views]
            pixels = correspondences(*images)
            tri = triangulate(*pixels, *(v["K"] for v in views), *poses, image_hw=RAW_HW)
            count = int(tri["keep"].sum())
            result.update(matches=len(pixels[0]), consistent=count,
                          epipolar_p90_px=float(np.quantile(tri["epipolar_px"], .9)),
                          accepted=bool(timing_valid and count >= max(32, .75 * len(pixels[0]))))
        except (ValueError, cv2.error) as exc:
            result["failure"] = str(exc)
        rows.append(result)
    report = dict(accepted=False, purpose="saved_calibration_reprojection_audit", independent_metrology=False,
                  reason="Reprojection alone cannot certify absolute metric/base accuracy",
                  calibration_sha256=digest(args.calibration), urdf_sha256=digest(args.urdf),
                  camera_info_sha256=digest(args.camera_info), capture_manifest_sha256=digest(args.captures / "frames.json"),
                  pairs=rows)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
