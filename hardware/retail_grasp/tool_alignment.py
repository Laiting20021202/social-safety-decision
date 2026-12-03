"""Associate moving OpenArm CAD surfaces with fixed-left depth before metric shelf control."""

from collections import deque

import numpy as np

from optical_docking import separation, transform

GROUPS = (
    ("openarm_right_link5", "openarm_right_link6", "openarm_right_link7"),
    ("openarm_right_hand",),
    ("openarm_right_left_finger", "openarm_right_right_finger"),
)


def sampled_links(samples, frames):
    parts = []
    for group in GROUPS:
        blocks = []
        for name in group:
            points = samples[name]
            index = np.linspace(0, len(points) - 1, min(680, len(points)), dtype=int)
            blocks.append(transform(frames[name], points[index]))
        parts.append(np.vstack(blocks))
    return parts


def observed_ranges(parts, camera_from_base, k, mm, *, normals=False):
    """Compare visible CAD depths, accounting for self-occlusion across all three groups."""
    pts = transform(camera_from_base, np.vstack(parts))
    labels = np.repeat(np.arange(3), [len(p) for p in parts])
    front = pts[:, 2] > 0.15
    points, labels = pts[front], labels[front]
    uv = np.rint(points[:, :2] / points[:, 2, None] * np.diag(k)[:2] + k[:2, 2]).astype(int)
    inside = ((uv >= 1) & (uv < np.array(mm.shape[::-1]) - 1)).all(1)
    points, uv, labels = points[inside], uv[inside], labels[inside]
    order = np.argsort(points[:, 2])
    _, take = np.unique((uv[:, 1] // 3 * (mm.shape[1] // 3 + 1) + uv[:, 0] // 3)[order], return_index=True)
    idx = order[take]
    xyz, uv, labels = points[idx], uv[idx], labels[idx]
    depth = mm[uv[:, 1], uv[:, 0]].astype(float) * 0.001
    optical = np.c_[(uv - k[:2, 2]) / np.diag(k)[:2], np.ones(len(uv))] * depth[:, None]
    if not normals:
        return xyz, optical, labels

    def at(offset):
        pixels = np.clip(uv + offset, [0, 0], np.asarray(mm.shape[::-1]) - 1)
        z = mm[pixels[:, 1], pixels[:, 0]].astype(float) * 0.001
        return np.c_[(pixels - k[:2, 2]) / np.diag(k)[:2], np.ones(len(pixels))] * z[:, None]

    east, west, north, south = [at(d) for d in ([2, 0], [-2, 0], [0, -2], [0, 2])]
    slopes = np.cross(east - west, south - north)
    length = np.linalg.norm(slopes, axis=1)
    valid = (length > 1.0e-7) & (
        np.max([abs(p[:, 2] - depth) for p in (east, west, north, south)], axis=0) < 0.015
    )
    slopes /= np.maximum(length[:, None], 1.0e-12)
    return xyz, optical, labels, slopes, valid


def observation_errors(parts, camera_from_base, k, mm):
    xyz, obs, labels = observed_ranges(parts, camera_from_base, k, mm)
    dz = abs(obs[:, 2] - xyz[:, 2])
    errors = []
    for label in range(3):
        region = dz[labels == label]
        # Unseen, occluded and out-of-range points count against the support fraction.
        accepted = region[region < 0.012]
        if len(region) < 12 or len(accepted) < max(10, 0.46 * len(region)):
            raise ValueError("finger, palm or wrist lacks independent depth support")
        errors.append(np.median(accepted))
    return np.asarray(errors)


def fit_camera(examples, initial, minimum=3):
    """Estimate one fixed camera pose using only the wrist and palm on the fitting exposures."""
    pose = np.linalg.inv(initial)
    from scipy.spatial.transform import Rotation

    for _ in range(16):
        clouds = []
        for parts, k, mm, _tip in examples:
            p, obs, labels, n, valid = observed_ranges(parts, pose, k, mm, normals=True)
            ok = valid & (labels < 2) & (abs(p[:, 2] - obs[:, 2]) < 0.024)
            if ok.sum() >= 30:
                clouds.append((p[ok], n[ok], ((obs[ok] - p[ok]) * n[ok]).sum(1)))
        if len(clouds) < minimum:
            raise ValueError("too few distinct visible wrist surfaces")
        centre = np.mean([p.mean(0) for p, n, e in clouds], axis=0)
        design = []
        target = []
        for p, n, e in clouds:
            J = np.c_[n, np.cross(p - centre, n) / 0.10]
            weights = np.minimum(1.0, 0.003 / np.maximum(abs(e), 1.0e-8)) / np.sqrt(len(e))
            design.append(J * weights[:, None])
            target.append(e * weights)
        step, _, _, singular = np.linalg.lstsq(np.vstack(design), np.concatenate(target), rcond=0.005)
        if (
            singular[-1] < 0.012 * singular[0]
            or np.linalg.norm(step[:3]) > 0.020
            or np.linalg.norm(step[3:]) > 0.016
        ):
            raise ValueError("visible wrist geometry is underconstrained")
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(step[3:] / 0.10).as_matrix()
        delta[:3, 3] = centre - delta[:3, :3] @ centre + step[:3]
        pose = delta @ pose
        if np.linalg.norm(step) < 0.0001:
            break
    return np.linalg.inv(pose)


class ToolAnchor:
    def __init__(self):
        self.samples = deque(maxlen=12)
        self.base_from_scene = None
        self.error = None
        self.stereo = deque(maxlen=5)

    def stereo_fix(self, sample, scene_from_left, chest, tick):
        # When both cameras see the same right hand, the complete chest image
        # is entirely withheld from the fit. Two camera positions resolve depth ambiguities.
        parts, k, mm, tip = sample
        chest_k, chest_mm, scene_from_chest = chest
        if np.linalg.norm(scene_from_left[:3, 3] - scene_from_chest[:3, 3]) < 0.15:
            raise ValueError("insufficient baseline for a stationary wrist check")
        observation_errors(parts, np.linalg.inv(scene_from_chest), chest_k, chest_mm)
        fitted = fit_camera([sample], scene_from_left, minimum=1)
        base_from_scene = fitted @ np.linalg.inv(scene_from_left)
        checks = [(parts, k, mm, scene_from_left), (parts, chest_k, chest_mm, scene_from_chest)]
        error = self.verify(base_from_scene, checks, tip)
        if self.stereo and (
            tick - self.stereo[-1][0] > 750_000_000
            or separation(base_from_scene, self.stereo[-1][1])[0] > 0.003
            or separation(base_from_scene, self.stereo[-1][1])[1] > 1.2
        ):
            self.stereo.clear()
        self.stereo.append((tick, base_from_scene, error))
        if len(self.stereo) >= 3 and tick - self.stereo[0][0] >= 250_000_000:
            self.error = max(x[2] for x in self.stereo)
            self.base_from_scene = base_from_scene

    def add(self, parts, k, mm, scene_from_left, tip, chest=None, tick=0):
        if self.base_from_scene is not None:
            return
        if chest is not None:
            try:
                self.stereo_fix((parts, k, mm, tip), scene_from_left, chest, tick)
                if self.base_from_scene is not None:
                    return
            except ValueError:
                self.stereo.clear()
        # Pair all examples in the current left optical frame. A later docking starts a new session.
        if self.samples and any(np.linalg.norm(tip - v[3]) < 0.028 for v in self.samples):
            return
        self.samples.append((parts, k, mm.copy(), tip.copy()))
        if len(self.samples) < 6:
            return
        data = list(self.samples)
        tips = np.array([d[3] for d in data])
        if (
            np.ptp(tips, axis=0).max() < 0.11
            or np.linalg.svd(tips - tips.mean(0), compute_uv=False)[1] < 0.042
        ):
            return
        # Interleave different poses, disjoint between fitting and independent depth checks.
        fit, hold = data[::2], data[1::2]
        base_from_left = fit_camera(fit, scene_from_left)
        candidate = base_from_left @ np.linalg.inv(scene_from_left)
        checks = [(p, K, m, scene_from_left) for p, K, m, _ in hold]
        self.error = self.verify(candidate, checks, tips.mean(0))
        self.base_from_scene = candidate

    @staticmethod
    def verify(candidate, checks, centre):
        def measure(proposal):
            return max(
                float(np.max(observation_errors(p, np.linalg.inv(proposal @ view), K, m)))
                for p, K, m, view in checks
            )

        worst = measure(candidate)
        if worst > 0.006:
            raise ValueError("withheld gripper depth disagrees")
        # A flat background can look like a single wrist surface. Reject a depth match
        # that survives a displacement of the whole tool at the held-out poses.
        from scipy.spatial.transform import Rotation

        alternatives = []
        fine = []
        for axis in np.eye(3):
            for sign in (-1, 1):
                shifted = candidate.copy()
                shifted[:3, 3] += sign * 0.018 * axis
                alternatives.append(shifted)
                micro = candidate.copy()
                micro[:3, 3] += sign * 0.003 * axis
                fine.append(micro)
                turned = np.eye(4)
                turned[:3, :3] = Rotation.from_rotvec(sign * np.deg2rad(4.0) * axis).as_matrix()
                turned[:3, 3] = centre - turned[:3, :3] @ centre
                alternatives.append(turned @ candidate)
                turned[:3, :3] = Rotation.from_rotvec(sign * np.deg2rad(0.8) * axis).as_matrix()
                turned[:3, 3] = centre - turned[:3, :3] @ centre
                fine.append(turned @ candidate)
        for alternate in alternatives:
            try:
                wrong = measure(alternate)
            except ValueError:
                continue
            if wrong < worst + 0.002:
                raise ValueError("independent wrist checks cannot resolve the base registration")
        translation, angle = separation(np.eye(4), candidate)
        if translation > 0.042 or angle > 5.0:
            raise ValueError("base and shelf exceed local taught-route reach")
        if worst < 0.003:
            for alternate in fine:
                try:
                    alternate_error = measure(alternate)
                except ValueError:
                    continue
                if alternate_error < worst + 0.001:
                    # The camera cannot distinguish a 3 mm facing stroke from registration error.
                    return max(worst, 0.006)
        return worst
