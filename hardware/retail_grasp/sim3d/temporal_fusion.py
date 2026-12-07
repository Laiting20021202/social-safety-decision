"""Use learned temporal occupancy in the measured collision scene.

A positive voxel can enlarge a current measured obstacle's envelope. It cannot
erase an observed obstacle, classify an unseen ray as free, or override the
human/robot/payload ownership decision. Unsupported predictions stay unknown.
"""

import numpy as np
from active.metric import bounds
from sim3d.stereo import calibration_sha
from sim3d.temporal_pair import HEAD_SHA, ORIGIN, SHAPE, VOXEL_M, joint_packet


def validate(result, views, q):
    if not result.get("processed", False):
        raise ValueError(f"Temporal decoder unavailable: {result.get('failure')}")
    expected = [
        {
            **{k: v[k] for k in ("camera_id", "stamp_ns", "rgb_sha256")},
            "calibration_sha256": calibration_sha(v["K"], v["base_from_optical"]),
        }
        for v in views
    ]
    if result["views"] != expected or result["q_sha256"] != joint_packet(q)["q_sha256"]:
        raise ValueError("Temporal decoder exposure/calibration/joints differ")
    model = result["model"]
    if (
        model["head_sha256"] != HEAD_SHA
        or tuple(model["shape"]) != SHAPE
        or not np.allclose(model["origin_m"], ORIGIN, atol=1e-8, rtol=0)
        or model["voxel_m"] != VOXEL_M
        or result.get("clearance_claim") is not False
    ):
        raise ValueError("Unexpected Temporal decoder grid or checkpoint")
    classes = np.asarray(result["classes"])
    if classes.shape != SHAPE or classes.dtype != np.uint8 or (classes > 2).any():
        raise ValueError("Invalid Temporal class volume")
    return classes


def envelope(result, views, q, live, boxes):
    """Expand the same 80 mm grouping used by shadow_boxes; no box count growth.

    live contains the current measured foreign cell centres, AFTER ownership.
    Each positive 12.5 mm voxel encloses one such measurement. Its envelope is
    unioned with that group's original point padding, never substituted for it.
    """
    classes = validate(result, views, q)
    live = np.asarray(live, float).reshape(-1, 3)
    bounds(boxes)
    output = [list(b) for b in boxes]
    supported = set()
    expanded = []
    if len(live):
        groups, group_ids = np.unique(
            np.floor(live / 0.08), axis=0, return_inverse=True
        )
        if len(groups) != len(boxes):
            raise ValueError("Temporal collision group does not match measured cells")
        cells = np.floor((live - np.asarray(ORIGIN)) / VOXEL_M).astype(int)
        inside = np.all((cells >= 0) & (cells < SHAPE), axis=1)
        for index in np.flatnonzero(inside):
            cell = tuple(cells[index])
            if classes[cell] == 0:
                continue
            supported.add(cell)
            lo = np.asarray(ORIGIN) + cells[index] * VOXEL_M
            group = group_ids[index]
            output[group][:3] = (
                np.minimum(output[group][:3], np.floor(lo * 1000)).astype(int).tolist()
            )
            output[group][3:] = (
                np.maximum(output[group][3:], np.ceil((lo + VOXEL_M) * 1000))
                .astype(int)
                .tolist()
            )
        expanded = [i for i, (a, b) in enumerate(zip(boxes, output)) if a != b]
    bounds(output)
    return output, {
        "head_sha256": HEAD_SHA,
        "sequence": result["sequence"],
        "metric_scale": result["metric_scale"],
        "supported_occupied_voxels": len(supported),
        "unverified_occupied_voxels": int((classes > 0).sum()) - len(supported),
        "expanded_live_groups": expanded,
        "observed_boxes_erased": 0,
        "clearance_claim": False,
        "policy": "positive voxels expand measured foreign envelopes; other predictions unknown",
    }
