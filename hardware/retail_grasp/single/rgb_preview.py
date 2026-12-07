"""Make an RGB-only RViz session. Reuse only the URDF and nominal pose for display."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from hand_observe import CAMERAS, next_rgb, source, station


def initialize(folder, robot):
    folder.mkdir(mode=0o700, parents=True)
    with source() as feed:
        _, first, stamps, *_ = next_rgb(feed, (0, 0))
        raw, views, *_ = next_rgb(feed, stamps)
    v = views[0]
    if not 0 < v["stamp_ns"] - first[0]["stamp_ns"] < 10**9:
        raise ValueError("No adjacent RGB pair")
    image = cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 1)
    np.savez(
        folder / "data.npz",
        camera1_jpeg=np.frombuffer(v["jpeg"], "u1"),
        previous=np.frombuffer(first[0]["jpeg"], "u1"),
        previous_ns=first[0]["stamp_ns"],
        camera1_stamps=[v["stamp_ns"], raw["views"][0]["info_stamp_ns"]],
        camera1_K=v["K"],
        camera1_D=np.zeros(5),
        camera1_model="plumb_bob",
        camera1_serial=CAMERAS["camera1"],
        camera1_size=image.shape[:2],
    )
    shutil.copyfile(robot / "native.urdf", folder / "native.urdf")
    prior = json.loads((robot / "request.json").read_text())
    req = dict(
        capture_sha256=station.digest(folder / "data.npz"),
        joints=prior["joints"],
        chest={"K": v["K"].tolist(), "size": list(image.shape[:2])},
        preview_only=True,
    )
    (folder / "request.json").write_text(json.dumps(req))
    (folder / "hand-display").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("robot", type=Path)
    args = p.parse_args()
    initialize(args.folder, args.robot)
