import argparse
import base64
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser("Measure mask erosion without changing control")
parser.add_argument("masks", type=Path)
parser.add_argument("archive", type=Path)
args = parser.parse_args()
root, source = args.masks, args.archive
item = json.loads((source / "sample-029-map.json").read_text())
ref = json.loads((source / "reference.json").read_text())
z = (
    np.frombuffer(zlib.decompress(base64.b64decode(item["optical_mm"])), "<u2").reshape(
        120, 160
    )
    * 0.001
)
with np.load(source / "anchor.npz") as d:
    K = d["K"]
y, x = np.indices(z.shape)
uvrect = np.stack([2 * x, 2 * y, np.ones_like(x)], axis=-1).reshape(-1, 3)
rays = uvrect @ np.linalg.inv(np.asarray(ref["K"])).T
uvz = rays @ K.T
uv = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(int)
valid = (
    (z.ravel() > 0.01)
    & (uv[:, 0] >= 0)
    & (uv[:, 0] < 640)
    & (uv[:, 1] >= 0)
    & (uv[:, 1] < 360)
)
base = cv2.imread(str(root / "sample29-mask.png"), 0) > 0
occluded = cv2.imread(str(root / "sample29_synthetic_hand-mask.png"), 0) > 0
hand = cv2.imread(str(root / "synthetic-hand-mask.png"), 0) > 0
core = cv2.erode(hand.astype("u1"), np.ones((7, 7), "u1")) > 0
boundary = hand & ~core
visible_proxy = base & ~hand
rows = []
for kernel in (1, 3, 5, 7):
    b = cv2.erode(base.astype("u1"), np.ones((kernel, kernel), "u1")) > 0
    m = cv2.erode(occluded.astype("u1"), np.ones((kernel, kernel), "u1")) > 0
    inside = np.zeros(len(uv), bool)
    inside[valid] = b[uv[valid, 1], uv[valid, 0]]
    rows.append(
        {
            "kernel_px": kernel,
            "raw_mask_retention": float(b.sum() / base.sum()),
            "visible_payload_pixel_proxy_retention": float(
                (m & visible_proxy).sum() / visible_proxy.sum()
            ),
            "temporal_points_in_payload_mask": int(inside.sum()),
            "synthetic_hand_leak_pixels": int((m & hand).sum()),
            "core_leak_pixels": int((m & core).sum()),
            "boundary_leak_pixels": int((m & boundary).sum()),
            "occluder_core_pixels": int(core.sum()),
            "occluder_boundary_pixels": int(boundary.sum()),
        }
    )
for row in rows:
    row["temporal_point_proxy_retention"] = (
        row["temporal_points_in_payload_mask"]
        / rows[0]["temporal_points_in_payload_mask"]
    )
(root / "erosion-report.json").write_text(
    json.dumps(
        {
            "source_stamp_ns": item["stamp_ns"],
            "notes": [
                "Kernel3/5/7 are square dimensions, not radii.",
                "Temporal point retention is relative to the original predicted bag mask, not ground-truth bag point labels.",
                "Pointmap rays projected to rawRGB with reference and anchor intrinsics; no model-depth obstacle erasure performed.",
                "Synthetic hand core is eroded3pixels (7x7 kernel); boundary is remaining shell.",
            ],
            "rows": rows,
        },
        indent=2,
    )
)
print(json.dumps(rows, indent=2))
