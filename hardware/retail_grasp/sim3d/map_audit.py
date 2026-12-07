"""Build a t0-anchored surface and independently check it against Isaac."""

import cv2
import numpy as np

from active.metric import depth


def rectified(rgb, z, raw_intrinsics, K):
    height, width = z.shape
    maps = cv2.initUndistortRectifyMap(
        raw_intrinsics, None, None, K, (320, 240), cv2.CV_32FC1
    )
    if rgb.shape[:2] != (height, width):
        raise ValueError("Depth and RGB size differ")
    color = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
    return color[::2, ::2], cv2.remap(z, *maps, cv2.INTER_NEAREST)[::2, ::2]


def raster(z, rgb, K, pose):
    v, u = np.nonzero((z > 0.16) & (z < 1.5))
    xyz = np.c_[2 * u, 2 * v, np.ones(len(u))] @ np.linalg.inv(K).T
    xyz = (xyz * z[v, u, None]) @ pose[:3, :3].T + pose[:3, 3]
    return xyz, rgb[v, u]


class Audit:
    def __init__(self, anchor):
        self.raw = anchor["K"]
        self.pose = anchor["pose"]
        self.original_rgb = anchor["rgb"]
        self.original_depth = anchor["depth"]
        self.K = None

    def prepare(self, reference):
        self.K = np.asarray(reference["K"], float)
        self.baseline_rgb, self.baseline = rectified(
            self.original_rgb, self.original_depth, self.raw, self.K
        )

    def estimate(self, rgb, item, scale):
        color, _ = rectified(rgb, self.original_depth, self.raw, self.K)
        raw = depth(item["optical_mm"]) * scale
        delta = np.max(abs(color.astype("f4") - self.baseline_rgb), axis=2)
        # Keep one surface per camera ray. With no current RGB evidence
        # of a change, use the measured t0 surface. Test both the pixel
        # and its neighborhood to preserve narrow foreground edges.
        static = (
            (delta <= 16.0)
            & (cv2.blur(delta, (5, 5)) <= 11.0)
            & (self.baseline > 0.16)
            & (self.baseline < 1.5)
        )
        # A monocular return behind an earlier occupied ray does not show
        # that the surface in front has disappeared. Suppress this ambiguous
        # rear point instead of painting a second copy of an object there.
        ambiguous = (
            (self.baseline > 0.16)
            & (self.baseline < 1.5)
            & (raw > self.baseline + 0.045)
            & ~static
        )
        estimate = np.where(static, self.baseline, np.where(ambiguous, 0.0, raw))
        return color, raw, estimate, static

    def compare(self, rgb, z_truth, item, scale):
        color, z = rectified(rgb, z_truth, self.raw, self.K)
        _, raw, est, reused = self.estimate(rgb, item, scale)
        support = (raw > 0.16) & (raw < 1.5) & (z > 0.16) & (z < 1.5)
        unchanged = (self.baseline > 0.16) & (abs(self.baseline - z) <= 0.008)
        errors = []
        for kind, mask in (
            ("static", support & unchanged),
            ("changed", support & ~unchanged),
        ):
            shown = mask & (est > 0.16)
            delta = np.abs(est[shown] - z[shown]) * 1000.0
            row = {"region": kind, "count": int(mask.sum()), "shown": int(shown.sum())}
            if len(delta):
                row.update(
                    p50_mm=round(float(np.median(delta)), 1),
                    p90_mm=round(float(np.quantile(delta, 0.9)), 1),
                    raw_p90_mm=round(
                        float(np.quantile(abs(raw[mask] - z[mask]) * 1000, 0.9)), 1
                    ),
                    reused=int((mask & reused).sum()),
                )
            errors.append(row)
        return raster(z, color, self.K, self.pose), errors
