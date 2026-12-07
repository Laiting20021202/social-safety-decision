"""Metric registration diagnostics for the native MASt3R dense heads.

Sparse correspondence support bounds where the interpolation is defined. The
returned maps are candidate measurements, not certificates of free space.
"""

import cv2
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree


def conservative_depth(match, dense, views):
    """Development-only free-ray candidate; never a clearance certificate.

    Fixed before the held-out trajectory audit: shared stereo scale, six robust
    fit iterations, a 5x5 minimum and 50 mm subtraction. Invalid neighbours stay
    unknown. No Isaac depth is an input. Both source identities and calibrations
    must match; a geometric fit alone says nothing about untextured regions.
    """
    if not match["processed"] or not dense["processed"]:
        raise ValueError("Incomplete dual depth evidence")
    from sim3d.stereo import validate_pair

    frames = validate_pair(views)
    for output in (match, dense):
        if len(output["views"]) != 2:
            raise ValueError("Missing dual depth source")
        for expected, received in zip(frames, output["views"]):
            if any(
                received.get(k) != expected[k]
                for k in ("camera_id", "stamp_ns", "rgb_sha256", "calibration_sha256")
            ):
                raise ValueError("Unrelated dual depth evidence")
    raw = np.asarray(dense["depth"], float)
    if raw.shape != (2, 280, 504):
        raise ValueError("Unexpected native depth shape")
    xyz = np.asarray(match["xyz_base"])
    if (
        xyz.ndim != 2
        or xyz.shape[1:] != (3,)
        or len(xyz) < 50
        or not np.isfinite(xyz).all()
        or np.asarray(match["pixel_uv"]).shape != (2, len(xyz), 2)
    ):
        raise ValueError("Insufficient metric depth anchors")
    predicted, measured = [], []
    for i, view in enumerate(frames):
        H = dense["processed_K"][i] @ np.linalg.inv(view["K"])
        pixels = np.c_[match["pixel_uv"][i], np.ones(len(match["xyz_base"]))] @ H.T
        uv = (pixels[:, :2] / pixels[:, 2:]).astype(np.float32)
        z = cv2.remap(
            raw[i].astype(np.float32),
            uv[:, :1],
            uv[:, 1:],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float("nan"),
        ).ravel()
        pose = view["base_from_optical"]
        target = ((match["xyz_base"] - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        predicted.append(z)
        measured.append(target)
    a, b = np.concatenate(predicted), np.concatenate(measured)
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0.12) & (b < 1.5)
    if valid.sum() < 100:
        raise ValueError("Insufficient metric depth anchors")
    scale = np.median(b[valid] / a[valid])
    for _ in range(6):
        error = abs(a * scale - b)
        keep = valid & (error < max(0.010, 2.5 * np.median(error[valid])))
        if keep.sum() < max(60, valid.sum() // 2):
            raise ValueError("No shared metric depth consensus")
        scale = np.median(b[keep] / a[keep])
    error = abs(a * scale - b)
    p90 = float(np.quantile(error[keep], 0.9))
    if not 0.05 < scale < 20 or p90 > 0.020:
        raise ValueError("Unstable stereo-anchored dense depth")
    fit_per_view = keep.reshape(2, -1).sum(1)
    if (fit_per_view < 30).any():
        raise ValueError("A camera lacks metric depth anchors")
    metric = raw * scale
    valid = np.isfinite(metric) & (metric > 0.12) & (metric < 1.5)
    valid = minimum_filter(
        valid.astype(np.uint8), size=(1, 5, 5), mode="constant", cval=0
    ).astype(bool)
    lower = (
        minimum_filter(
            np.where(np.isfinite(metric), metric, -np.inf),
            size=(1, 5, 5),
            mode="constant",
            cval=-np.inf,
        )
        - 0.050
    )
    lower[~valid] = np.nan
    return {
        "depth_m": metric,
        "lower_m": lower,
        "valid": valid,
        "scale": float(scale),
        "fit_points": fit_per_view.tolist(),
        "fit_residual_p90_m": p90,
        "clearance_claim": False,
    }


def similarity(source, target):
    a, b = np.asarray(source, float), np.asarray(target, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 30:
        raise ValueError("At least 30 paired 3-D anchors are required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid metric registration anchors")
    x, y = a - a.mean(0), b - b.mean(0)
    if np.linalg.svd(x, compute_uv=False)[1] < 0.025:
        raise ValueError("Degenerate metric registration support")
    u, singular, v = np.linalg.svd(x.T @ y / len(x))
    d = np.diag([1.0, 1.0, np.linalg.det(u @ v)])
    rotation = u @ d @ v
    scale = (singular * d.diagonal()).sum() * len(x) / np.square(x).sum()
    if not 0.1 < scale < 10:
        raise ValueError("Unstable metric scale")
    return scale, rotation, b.mean(0) - scale * a.mean(0) @ rotation


def register(match, views):
    """Robust Sim(3), then local axial residuals, using RGB/calibration only."""
    result = []
    for index, view in enumerate(views):
        raw = np.asarray(match["dense_pointmaps"][index], float)
        h, w = raw.shape[:2]
        # Workers resize the full 640x360 image without cropping.
        uv = (np.asarray(match["pixel_uv"][index]) + 0.5) * [w / 640, h / 360] - 0.5
        xy = np.rint(uv).astype(int)
        target = np.asarray(match["xyz_base"], float)
        source = raw[xy[:, 1], xy[:, 0]]
        keep = np.ones(len(source), bool)
        for _ in range(6):
            scale, R, t = similarity(source[keep], target[keep])
            residual = np.linalg.norm(scale * source @ R + t - target, axis=1)
            keep = residual < max(0.010, np.median(residual) * 2.5)
        if keep.sum() < 30:
            raise ValueError("No robust metric registration")
        pose = np.asarray(view["base_from_optical"], float)
        metric = scale * raw @ R + t
        optical = (metric - pose[:3, 3]) @ pose[:3, :3]
        sparse_z = ((target - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        predicted_z = ((scale * source @ R + t - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        v, u = np.indices((h, w))
        grid = np.stack([u, v], -1).reshape(-1, 2)
        distance, nearest = cKDTree(uv[keep]).query(grid)
        supported = distance.reshape(h, w) <= 12
        correction = (sparse_z - predicted_z)[keep][nearest].reshape(h, w)
        z = optical[:, :, 2] + np.where(supported, correction, 0.0)
        supported &= np.isfinite(z) & (z > 0.12) & (z < 1.5)
        # This is an empirical residual diagnostic. It is not a validated
        # worst-case bound for unseen surfaces or object boundaries.
        p90 = float(np.quantile(residual[keep], 0.9))
        result.append(
            {
                "camera_id": view["camera_id"],
                "depth_m": z,
                "supported": supported,
                "native_uv": grid.reshape(h, w, 2),
                "scale": float(scale),
                "fit_points": int(keep.sum()),
                "fit_residual_p90_m": p90,
                "clearance_claim": False,
            }
        )
    return result
