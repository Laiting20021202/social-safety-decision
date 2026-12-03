"""Estimate a side-lying packet pose from the red end seal in a fixed D415 view."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Seal:
    base_xyz: np.ndarray
    count: int
    spread: np.ndarray


def candidates(bgr, depth_m, K, base_from_camera, low, high):
    """Use only fresh color/depth and base-frame bounds. Missing depth is never interpolated."""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    red = (
        ((h < 10) | (h > 168))
        & (s > 90)
        & (v > 75)
        & np.isfinite(depth_m)
        & (depth_m > 0.18)
        & (depth_m < 1.2)
    )
    y, x = np.nonzero(red)
    z = depth_m[y, x]
    pts = np.column_stack([(x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z])
    pts = pts @ base_from_camera[:3, :3].T + base_from_camera[:3, 3]
    keep = np.all((pts > low) & (pts < high), axis=1)
    pts, x, y = pts[keep], x[keep], y[keep]
    mask = np.zeros(h.shape, np.uint8)
    mask[y, x] = 1
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    hits = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 18:
            continue
        points = pts[labels[y, x] == i]
        if len(points) < 12:
            continue
        q = np.quantile(points, [0.1, 0.5, 0.9], axis=0)
        hits.append(Seal(q[1], len(points), q[2] - q[0]))
    return hits


def detect_seal(bgr, depth_m, K, T, expected, span):
    hits = candidates(bgr, depth_m, K, T, expected - span, expected + span)

    def score(obs):
        return np.linalg.norm((obs.base_xyz - expected) / span) - 0.22 * np.log1p(
            min(obs.count, 600) / 25
        )

    valid = [c for c in hits if c.spread[0] < 0.039 and c.spread[2] > 0.010]
    if not valid:
        return None
    return min(valid, key=score)
