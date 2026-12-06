"""Image change indicator for stationary cameras. Never a human safety device."""

import cv2
import numpy as np


def change(reference, frame):
    if reference.shape != frame.shape or reference.ndim != 3:
        raise ValueError("RGB format changed")
    a, b = [
        cv2.GaussianBlur(cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA), (5, 5), 0)
        for im in (reference, frame)
    ]
    delta = cv2.absdiff(a, b).max(axis=2)
    mask = cv2.morphologyEx((delta > 26).astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
