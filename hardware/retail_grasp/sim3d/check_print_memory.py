"""Replay a partial SAM pouch mask, with optional RGB occlusion and no controller."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]

from sim3d.dual_bridge import frames
from sim3d.hand_bridge import pouch_pose
from sim3d.pouch_rgb import ShelfPrint
from sim3d.shared_semantics import pouch_features, print_search


def clip(mask):
    indices = np.flatnonzero(mask)
    result = np.zeros_like(mask)
    result.flat[indices[:len(indices) // 10]] = True
    return result


def replay(folder, *, occlude_rgb=False):
    memory, observer, results = None, ShelfPrint(), []
    for file in sorted(folder.glob("sample-*-rgbd.npz"), key=lambda p: int(p.name.split("-")[1])):
        with np.load(file.with_name(file.name.replace("-rgbd", ""))) as raw:
            sample = dict(raw)
        with np.load(file) as frame:
            hand, pouch = frame["hand"].astype(bool), frame["pouch"].astype(bool)
            cloud = pouch_features(frame, pouch, hand)
        q = sample["q"]
        stamp = int(sample["camera_stamps_ns"][0])
        if "pouch_prior" in sample:
            views = frames(sample)
            partial = np.stack([clip(mask) for mask in pouch])
            region = print_search(memory, stamp, q, sample["pouch_prior"], views, partial, hand)
            if region is not None:
                if occlude_rgb:
                    # Keep past RGB and point maps intact. Cover the lower
                    # part of the current print in both control and test.
                    for field, mask in zip(("rgb", "wrist_rgb"), pouch, strict=True):
                        y, x = np.where(mask)
                        if len(y):
                            sample[field][int(np.median(y)):, x.min():x.max()+1] = 87
                args = observer, sample, views, partial, hand
                before = pouch_pose(*args)
                after = pouch_pose(*args, search=region)
                results.append(dict(seq=int(sample["seq"]), source_ns=memory[0],
                                    stamp_ns=stamp, original=before is not None,
                                    with_memory=after is not None,
                                    search_views=[] if after is None else after["search_views"],
                                    rms_px=None if after is None else after["reprojection_px"]))
        # Each counterfactual starts from the unmodified past. Never feed
        # repaired masks or the current fit back into previous measurements.
        if hand.any():
            memory = None
        elif len(cloud) >= 12:
            memory = stamp, q, cloud
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--occlude-rgb", action="store_true",
                        help="Cover the current pouch below its median mask row in both images")
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, occlude_rgb=args.occlude_rgb), indent=2, allow_nan=False))
