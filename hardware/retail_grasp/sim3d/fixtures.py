"""Static authored fixtures of the SHA-pinned Isaac three-pouch scene.

Only surveyed/task setup values enter here, never current simulated pouch or
human poses. The explicit empty initial shelf is specific to this experiment.
"""

import hashlib
import json

import numpy as np

STUDY_SHA = "3fe2c2f8876ddd4b989ce9c39a7afb1df25ecb8b53426fc07fe2b25d280ff6d9"


def manifest(fixture, nominal_feed, source_z):
    board, deck = fixture["board_x_m"], fixture["deck_z_m"]
    feed = np.asarray(nominal_feed, float)
    if feed.shape != (3,) or not np.isfinite([*feed, board, deck, source_z]).all():
        raise ValueError("Invalid authored fixture survey")
    boxes = [
        ("floor", [0, 0, -0.49], [2, 2, 0.04]),
        ("support", [0, 0, -0.235], [0.16, 0.15, 0.47]),
        ("feed_table", [0.04, feed[1] - 0.035, source_z - 0.015], [0.23, 0.35, 0.03]),
        (
            "feed_edge",
            [feed[0] + 0.015, feed[1], source_z + 0.018],
            [0.009, 0.17, 0.036],
        ),
        ("shelf", [board - 0.102, -0.13, deck - 0.020], [0.204, 0.30, 0.04]),
        ("backboard", [board + 0.009, -0.13, deck + 0.130], [0.018, 0.33, 0.26]),
    ]
    return {
        "scene_kind": "pinned_three_bag",
        "study_sha256": STUDY_SHA,
        "frame": "openarm_body_link0",
        "initial_registered_pouches": 0,
        "source": "authored static fixture, not dynamic simulator truth",
        "boxes": [
            {"id": name, "center": center, "size": size} for name, center, size in boxes
        ],
    }


def write(folder, fixture, nominal_feed, source_z):
    value = manifest(fixture, nominal_feed, source_z)
    raw = json.dumps(value, allow_nan=False, indent=2).encode()
    (folder / "sim-fixture.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
