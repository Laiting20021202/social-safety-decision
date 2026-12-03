"""Create an isolated Isaac fixture with a surveyed rack or alternative camera pose."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import numpy as np


def translated_fixture(source, destination, delta_x, *, camera_eye=None, camera_target=None):
    if not -.08 <= delta_x <= .08:
        raise ValueError("Study rack translation is limited to ±80 mm")
    if (camera_eye is None) != (camera_target is None):
        raise ValueError("Provide both the simulated camera center and its target")
    fixture = json.loads((source/"fixture.json").read_text())
    if camera_eye is not None:
        eye, target = np.asarray(camera_eye,dtype=float), np.asarray(camera_target,dtype=float)
        if eye.shape!=(3,) or target.shape!=(3,) or not np.isfinite([eye,target]).all():
            raise ValueError("Camera and target must be finite base-frame XYZ")
        forward = target-eye
        if np.linalg.norm(forward)<1e-6:
            raise ValueError("Camera and target coincide")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward,[0.,0.,1.])
        if np.linalg.norm(right)<1e-6:
            raise ValueError("Camera view direction needs a horizontal component")
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3,:3] = np.column_stack((right,np.cross(forward,right),forward))
        pose[:3,3] = eye
        fixture["left_base_from_optical"] = pose.tolist()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("three-bag-bc.npz", "three-bag-clear-return.npz", "release-calibration.json",
                 "multimodal-act.npz", "multimodal-rbf.npz", "contact-head.json"):
        copyfile(source/name,destination/name)
    fixture["board_x_m"] += delta_x
    fixture["simulation_rack_translation_m"] = [delta_x,0.,0.]
    (destination/"fixture.json").write_text(json.dumps(fixture,indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--delta-x-m", type=float, required=True)
    cli.add_argument("--camera-eye", type=float, nargs=3, metavar=("X","Y","Z"))
    cli.add_argument("--camera-target", type=float, nargs=3, metavar=("X","Y","Z"))
    options = cli.parse_args()
    translated_fixture(options.source,options.destination,options.delta_x_m,
                       camera_eye=options.camera_eye,camera_target=options.camera_target)
