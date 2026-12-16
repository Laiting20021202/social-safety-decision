"""Check the physical line of sight using camera-native, audit-only RTX depth."""

import numpy as np

KEYS = ("hand_vertices_m", "other_hand_vertices_m")


def optical_rays(vertices, pose, k, bounds, depth_mm):
    """Count vertices whose ray first meets the card at the measured depth."""
    c = pose[:3, 3]
    delta = vertices - c
    xyz = delta @ pose[:3, :3]
    # This is the raw RTX image, preceding the per-camera principal-point remap.
    uv = np.rint(xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-8) * k.diagonal()[:2] + [320, 180])
    valid = (xyz[:, 2] > 0.015) & (uv >= 0).all(1) & (uv < [640, 360]).all(1)
    visible = valid & (depth_mm > 0) & (abs(depth_mm * 0.001 - xyz[:, 2]) <= 0.012)
    panel = np.zeros(len(valid), bool)
    if bounds is not None:
        safe = np.where(abs(delta) < 1.0e-12, 1.0e-12, delta)
        along = (np.asarray(bounds)[:, None, :] - c) / safe
        near = along.min(axis=0).max(axis=1)
        far = along.max(axis=0).min(axis=1)
        panel = (
            valid
            & (near > 0)
            & (near <= far)
            & (near < 1)
            & (depth_mm > 0)
            & (abs(depth_mm * 0.001 - near * xyz[:, 2]) <= 0.006)
        )
    return dict(
        projected=int(valid.sum()),
        blocked=int(panel.sum()),
        visible=len(np.unique(uv[visible], axis=0)),
        fraction=float(panel.sum() / valid.sum()) if valid.any() else None,
    )


def classify(views):
    """Both views must contain the hand projection for the strict endpoint."""
    full = [v["projected"] >= 10 and v["fraction"] >= 0.95 and v["visible"] == 0 for v in views]
    any_blocked = any(v["blocked"] >= 10 for v in views)
    visible = any(v["visible"] >= 3 for v in views)
    if all(full):
        return "both_blocked"
    if any(full) and visible:
        return "one_blocked_other_visible"
    if any_blocked and visible:
        return "partial"
    if any_blocked:
        return "masked_uncertain"
    return "visible" if visible else "unobserved"


def measure(sim, row):
    result = []
    for i, key in enumerate(KEYS):
        if key not in row:
            continue
        v = np.asarray(row[key])
        depths = np.load(sim / "audit-depth" / f"{row['stamp_ns']}-{key}.npy")
        views = [
            optical_rays(v, np.asarray(p), np.asarray(k), row["panel_bounds_m"], d)
            for p, k, d in zip(row["optical_poses"], row["intrinsics"], depths, strict=True)
        ]
        pixels = row["other_visible_pixels" if i else "visible_pixels"]
        result.append(
            dict(
                hand=i,
                category=classify(views),
                lo=v.min(0),
                hi=v.max(0),
                **{
                    f"{view}_{metric}": x
                    for view, values in zip(("chest", "wrist"), views)
                    for metric, x in values.items()
                },
                original_pixels=pixels,
            )
        )
    return result
