"""Register the printed pouch from RGB when enough of its surface is visible."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def solve_print(local, pixels, intrinsics, camera, center, rotation, *, max_shift=.050, max_angle=37.):
    """Reject spurious planar fits and poses far from the tracked shelf pouch."""
    local = np.asarray(local, dtype=np.float64)
    pixels = np.asarray(pixels, dtype=np.float64)
    if len(local) < 10:
        return None
    good, rv, t, inliers = cv2.solvePnPRansac(
        local,
        pixels,
        intrinsics,
        None,
        iterationsCount=150,
        reprojectionError=2.5,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not good or inliers is None or len(inliers) < 9:
        return None
    keep = inliers.ravel()
    a, uv = local[keep], pixels[keep]
    if np.ptp(a[:, 1:], axis=0).min() < 0.030:
        return None
    rv, t = cv2.solvePnPRefineLM(a, uv, intrinsics, None, rv, t)
    optical, _ = cv2.Rodrigues(rv)
    if (a @ optical.T + t.ravel())[:, 2].min() < 0.14:
        return None
    pixels_fit = cv2.projectPoints(a, rv, t, intrinsics, None)[0][:, 0]
    rms = float(np.sqrt(np.mean(np.sum((pixels_fit - uv) ** 2, axis=1))))
    T, p = camera[:3, :3], camera[:3, 3]
    found, facing = T @ t.ravel() + p, T @ optical
    shift = np.linalg.norm(found - center)
    angle = Rotation.from_matrix(rotation.T @ facing).magnitude()
    if rms > 1.9 or shift > max_shift or angle > np.deg2rad(max_angle):
        return None
    return found, facing, len(keep), rms


class ShelfPrint:
    def __init__(self):
        from visual_pouch import FilmObserver

        self.print = FilmObserver()

    def camera_estimate(self, rgb, K, camera, outline, center, rotation, *, mask=None):
        optical = (outline - camera[:3, 3]) @ camera[:3, :3]
        if optical[:, 2].min() < 0.14:
            return None
        xy = optical @ K.T
        uv = xy[:, :2] / xy[:, 2:]
        h, w = rgb.shape[:2]
        margin = np.ceil(0.044 * K[0, 0] / optical[:, 2].min()).astype(int)
        x, y = np.maximum(uv.min(0).astype(int) - margin, 0)
        X, Y = np.minimum(uv.max(0).astype(int) + margin, [w, h])
        if min(X - x, Y - y) < 24:
            return None
        patch = cv2.cvtColor(rgb[y:Y, x:X], cv2.COLOR_RGB2GRAY)
        patch = cv2.resize(patch, None, fx=2.0, fy=2.0)
        if mask is not None:
            if mask.shape != (h, w) or mask.dtype != bool:
                raise ValueError(
                    "Pouch mask does not match the registered RGB exposure"
                )
            mask = cv2.resize(
                mask[y:Y, x:X].astype(np.uint8),
                (patch.shape[1], patch.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        keys, desc = self.print.sift.detectAndCompute(patch, mask)
        if desc is None:
            return None
        candidates = {}
        for model, reference in self.print.templates:
            for pair in self.print.matcher.knnMatch(desc, reference, k=2):
                if len(pair) != 2:
                    continue
                near, second = pair
                score = near.distance / max(1e-6, second.distance)
                if score < 0.77 and score < candidates.get(near.queryIdx, (1.0,))[0]:
                    candidates[near.queryIdx] = score, model[near.trainIdx]
        if not candidates:
            return None
        pixels = [(np.array(keys[i].pt) + 0.5) / 2.0 - 0.5 + [x, y] for i in candidates]
        points = [point for _, point in candidates.values()]
        return solve_print(points, pixels, K, camera, center, rotation)

    def observe(self, trial, outline, center, rotation):
        # Refresh both Isaac 4.5 RTX vertex buffers before sampling. The
        # pinned study uses the same render-only nudge for stationary skins.
        # The estimated pose still comes only from the resulting RGB.
        for pouch in trial.packets:
            positions, bands = pouch.state()
            pouch.asset.update_visual(positions + [0.0, 0.0, 1e-6], bands)
        trial.world.render()
        for pouch in trial.packets:
            pouch.update_skin()
        for _ in range(6):
            trial.world.render()
        estimates = []
        for name, cam in (("chest", trial.chest), ("left", trial.side)):
            rgba = cam.get_rgba()
            if rgba is None or rgba.shape != (360, 640, 4):
                continue
            K = cam.get_intrinsics_matrix().astype(np.float64)
            T = np.asarray(trial.fixture[f"{name}_base_from_optical"])
            estimate = self.camera_estimate(
                rgba[:, :, :3], K, T, outline, center, rotation
            )
            if estimate is not None:
                estimates.append((*estimate, name))
        if not estimates:
            return None
        if len(estimates) == 2:
            a, b = estimates
            delta = Rotation.from_matrix(a[1].T @ b[1]).magnitude()
            if np.linalg.norm(a[0] - b[0]) > 0.022 or delta > np.deg2rad(18):
                return None
        return min(estimates, key=lambda row: row[3] / np.sqrt(row[2]))
