"""Forward/backward RGB feature tracking between semantic hand detections."""

from collections import deque

import cv2
import numpy as np


def advance(before, after, mask):
    """Keep only connected detections with mutually consistent local motion."""
    moved = np.zeros_like(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        if stats[i, 4] < 80:
            continue
        part = (labels == i).astype("u1")
        pts = cv2.goodFeaturesToTrack(before, 48, 0.008, 4, mask=part)
        if pts is None or len(pts) < 5:
            continue
        options = dict(winSize=(19, 19), maxLevel=3)
        nxt, ok, err = cv2.calcOpticalFlowPyrLK(before, after, pts, None, **options)
        back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, nxt, None, **options)
        good = (
            ((ok & again).ravel() > 0)
            & (err.ravel() < 28)
            & (np.linalg.norm((back - pts)[:, 0], axis=1) < 1.6)
        )
        if good.sum() < max(5, len(pts) * 0.30):
            continue
        matrix, keep = cv2.estimateAffinePartial2D(
            pts[good], nxt[good], ransacReprojThreshold=4
        )
        if (
            matrix is None
            or keep.sum() < max(5, good.sum() * 0.55)
            or not 0.72 < np.linalg.det(matrix[:, :2]) < 1.38
        ):
            continue
        moved |= cv2.warpAffine(part, matrix, mask.shape[::-1], flags=cv2.INTER_NEAREST)
    return moved


class HandFlow:
    def __init__(self):
        self.frames = deque(maxlen=40)
        self.mask = None
        self.seed_ns = 0
        self.last_sam = 0

    def update(self, stamp, image, fast, semantic=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        chroma = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 1:]

        def appearance(color, mask):
            return np.median(color[mask != 0], axis=0)

        if self.frames and not 0 < stamp - self.frames[-1][0] <= 250_000_000:
            self.frames.clear()
            self.mask = None
            self.seed_ns = 0
        if (
            self.frames
            and self.mask is not None
            and self.mask.any()
            and stamp - self.seed_ns <= 1_400_000_000
        ):
            self.mask = advance(self.frames[-1][1], gray, self.mask)
        else:
            self.mask = np.zeros_like(gray)
        self.frames.append((stamp, gray, chroma))
        if semantic is not None and self.last_sam < semantic[0] <= stamp:
            t, mask = semantic
            self.last_sam = t
            if mask.any() and stamp - t <= 2_000_000_000:
                history = [(g, c) for s, g, c in self.frames if s >= t]
                if any(s == t for s, *_ in self.frames):
                    region = mask.astype("u1")
                    for (previous, _), (current, _) in zip(history, history[1:]):
                        region = advance(previous, current, region)
                        if not region.any():
                            break
                    if region.any():
                        self.mask = region
                        self.reference = appearance(history[0][1], mask)
                        self.seed_ns = t
        if fast.any():
            self.reference = appearance(chroma, fast)
            self.mask = fast.copy()
            self.seed_ns = stamp
        if self.mask.any() and not fast.any():
            if np.linalg.norm(appearance(chroma, self.mask) - self.reference) > 14:
                self.mask.fill(0)
        return self.mask.copy()
