"""Independent RGB correspondences check metric pointmaps; no depth is invented."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sim3d.stereo import RAW_HW, calibration_sha, triangulate, validate_pair


def audit_matches(views, arrays, pixels):
    """Report held-out errors in metres using disjoint 20-pixel image cells."""
    a, b = validate_pair(views)
    uv = [np.asarray(p, float) for p in pixels]
    tri = triangulate(*uv, a["K"], b["K"], a["base_from_optical"], b["base_from_optical"], image_hw=RAW_HW)
    uv = [p[tri["keep"]] for p in uv]
    truth = tri["xyz_base"]
    if len(truth) < 32:
        raise ValueError("Stereo audit needs 32 geometrically consistent common features")
    # SIFT may return multiple orientations at the same pixel. They cannot
    # supply separate validation evidence or leak into the training partition.
    cells = np.floor(uv[0] / 20).astype(int)
    _, unique = np.unique(cells, axis=0, return_index=True)
    uv, truth, cells = [p[unique] for p in uv], truth[unique], cells[unique]
    held = cells.sum(axis=1) % 2 == 1
    if (len(truth) < 32 or min(held.sum(), (~held).sum()) < 8
            or any(np.ptp(p, axis=0).min() < 65 for p in uv)):
        raise ValueError("Stereo audit lacks spatially independent fit/validation features")
    reports = []
    for eye, view in enumerate((a, b)):
        grid = np.asarray(arrays["image_uv"][eye]).reshape(-1, 2)
        points = np.asarray(arrays["pointmap_base"][eye]).reshape(-1, 3)
        confidence = np.asarray(arrays["point_confidence"][eye]).ravel()
        valid = np.isfinite(grid).all(1) & np.isfinite(points).all(1) & np.isfinite(confidence) & (confidence > 1)
        if not valid.any():
            raise ValueError("No finite supported pointmap for stereo audit")
        distance, index = cKDTree(grid[valid]).query(uv[eye])
        measured = points[valid][index]
        usable = distance <= 2.5
        train, test = usable & ~held, usable & held
        if min(train.sum(), test.sum()) < 8:
            raise ValueError("Too few pointmap samples at independent stereo features")
        pose = view["base_from_optical"]
        expected = (truth - pose[:3, 3]) @ pose[:3, :3]
        observed = (measured - pose[:3, 3]) @ pose[:3, :3]
        if np.any(observed[usable, 2] <= .05):
            raise ValueError("Pointmap lies behind its calibrated camera")
        scale = float(np.median(expected[train, 2] / observed[train, 2]))
        error = np.linalg.norm(measured[test] - truth[test], axis=1)
        reports.append(dict(camera_id=view["camera_id"], fit_points=int(train.sum()),
                            heldout_points=int(test.sum()), suggested_scale=scale,
                            p50_m=float(np.median(error)), p90_m=float(np.quantile(error, .9))))
    report = dict(processed=True, passed=all(r["p90_m"] <= .012 for r in reports),
                  threshold_m=.012, independent_metrology=False, views=reports,
                  stamps_ns=[v["stamp_ns"] for v in (a, b)],
                  rgb_sha256=[v["rgb_sha256"] for v in (a, b)],
                  calibration_sha256=[calibration_sha(v["K"], v["base_from_optical"]) for v in (a, b)])
    return report


def audit_pair(views, arrays, boxes=((), ())):
    from rgb_start import correspondences

    images = [cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), cv2.IMREAD_COLOR) for v in views]
    pixels = correspondences(*images)
    keep = np.ones(len(pixels[0]), dtype=bool)
    for uv, eye in zip(pixels, boxes, strict=True):
        for x, y, width, height in eye:
            keep &= ~((uv[:, 0] >= x - 12) & (uv[:, 0] <= x + width + 12)
                      & (uv[:, 1] >= y - 12) & (uv[:, 1] <= y + height + 12))
    return audit_matches(views, arrays, [p[keep] for p in pixels])
