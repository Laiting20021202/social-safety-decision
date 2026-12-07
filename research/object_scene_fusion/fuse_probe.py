"""Audit same-exposure instance masks against Temporal foreground, without control IO."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "hardware/retail_grasp"),
    str(ROOT / "hardware/retail_grasp/single"),
]
from active.metric import GRID, SelfFilter, World, clusters, depth, foreground_depth
from active.worker import grasp_transform
from route import JOINTS, LEFT_FINGER, SHELF
from taught import load_route


def verified_mask(file, sample, stamp):
    with np.load(file, allow_pickle=False) as record:
        mask = record["mask"]
        expected = hashlib.sha256(sample["rgb"].tobytes()).hexdigest()
        if (
            stamp <= 0
            or int(record["stamp_ns"]) != stamp
            or int(record["seq"]) != int(sample["seq"])
            or int(record["tick"]) != int(sample["tick"])
            or str(record["rgb_source_sha256"]) != expected
            or not np.array_equal(record["q"], sample["q"])
            or mask.shape != sample["rgb"].shape[:2]
            or mask.dtype != bool
        ):
            raise ValueError("Instance mask does not identify this RGB exposure")
        return mask.copy()


def audit(folder, masks, assets):
    ref = json.loads((folder / "reference.json").read_text())
    anchor = np.load(folder / "anchor.npz")
    robot = SelfFilter.load((folder / "model/native.urdf").read_text(), assets)
    world = World(ref, robot)
    world.register_static(anchor["q"], [[0.10, -0.295, 0.175], [0.29, 0.035, 0.47]])
    remap = cv2.initUndistortRectifyMap(
        anchor["K"], np.zeros(5), None, np.asarray(ref["K"]), (320, 240), cv2.CV_32FC1
    )
    bag = grasp_transform(load_route()["packets"][0])
    rows = []
    for file in sorted(folder.glob("sample-???.npz")):
        seq = int(file.stem[7:])
        sample = np.load(file)
        item = json.loads((folder / f"sample-{seq:03d}-map.json").read_text())
        q = sample["q"]
        held = bag if bool(sample["loaded"]) else None
        scene = world.update(item, q, held=held)
        file = masks / f"single-mask-{seq:03d}.npz"
        if not file.exists() or held is None:
            continue
        # The model trial must preserve the exact RGB exposure used here.
        raw = verified_mask(file, sample, item["stamp_ns"]).astype("u1")
        mask = cv2.remap(raw, *remap, cv2.INTER_NEAREST)[::2, ::2] > 0
        z = depth(item["optical_mm"]) * scene["scale"]
        seen = world.known & (z > 0.16) & (z < 1.5)
        xyz = world.origin + world.rays * z[:, :, None]
        obscured = np.zeros(seen.shape, bool)
        groups = robot.ownership(xyz[seen], q, world.origin, held)
        obscured[seen] = np.logical_or.reduce(groups)
        error = scene["residual_mm"] / 1000
        foreground = foreground_depth(world.z0, z, seen & ~obscured, error)
        frames = robot.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
        pose = (
            np.linalg.solve(frames["openarm_body_link0"], frames[SHELF["tip_link"]])
            @ held
        )
        local = (xyz - pose[:3, 3]) @ pose[:3, :3]
        distance = np.linalg.norm(
            np.maximum(abs(local) - [0.020, 0.075, 0.100], 0), axis=2
        )
        candidate = mask & seen & (distance <= 0.065)
        remainder = foreground & ~candidate
        boxes, _ = clusters(xyz[remainder], np.zeros(GRID, "u1"), 0.0125 + error)
        rows.append(
            {
                "seq": seq,
                "stamp_ns": item["stamp_ns"],
                "rgb_sha256": hashlib.sha256(sample["rgb"].tobytes()).hexdigest(),
                "model_mask_pixels": int(mask.sum()),
                "foreground_before": int(foreground.sum()),
                "candidate_payload_points": int((foreground & candidate).sum()),
                "foreground_after": int(remainder.sum()),
                "new_boxes_after": boxes,
                "retained_boxes_before": scene["retained_box_count"],
                "scale": scene["scale"],
                "residual_mm": scene["residual_mm"],
            }
        )
    return {
        "mode": "offline counterfactual only",
        "control_changed": False,
        "source": str(folder),
        "rows": rows,
        "limitation": "No automatic semantics, no obstacle-clearing authority, no full-sequence success; 65 mm association envelope is a hypothesis, not a validated safety bound.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.archive, args.masks, args.assets)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
