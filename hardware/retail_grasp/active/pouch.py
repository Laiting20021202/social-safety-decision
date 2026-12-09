"""Bounded in-plane registration of the pouch held in front of the chest camera."""

import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# The plane is a working prior, not a depth measurement of the carried pouch.
HALF_THICKNESS = 0.007
MAX_SHIFT, MAX_ROLL = 0.012, np.deg2rad(5.0)
MAX_DEPTH = .008
REPEAT_LIMIT = [.004, .004, np.deg2rad(1.5), .003]
SHELF_RISES = (.005, .010, .020, .030, .050, .070)
CARRY_TRIM_FRACTIONS = (.75, .5, .25, 0.)


def pouch_hits_shelf(reason):
    return re.search(r"(?<![\w/])(?:shelf/carried_pouch|carried_pouch/shelf)(?![\w/])", str(reason)) is not None


def pouch_hits_reference(reason):
    return re.search(r"(?<![\w/])(?:reference_pouch/carried_pouch|carried_pouch/reference_pouch)(?![\w/])",
                     str(reason)) is not None


def pouch_bottom(frame):
    return frame[2, 3] - np.abs(frame[2, :3]) @ [.020, .075, .100]


def reference_bounds(scene):
    front, back = scene["occupied_front_m"], scene["board_x_m"]
    y, z = scene["occupied_center_m"][1], scene["deck_z_m"]
    return np.array([[front - .009, y - .082, z], [back + .009, y + .082, z + .250]])


def corrected_grasp(nominal, adjustment):
    """Apply dy, dz, roll and optional measured normal shift in the nominal bag frame."""
    if adjustment is None:
        return nominal
    delta = np.asarray(adjustment, dtype=float)
    if (
        delta.shape not in ((3,), (4,))
        or not np.isfinite(delta).all()
        or np.linalg.norm(delta[:2]) > MAX_SHIFT
        or abs(delta[2]) > MAX_ROLL
        or len(delta) == 4 and abs(delta[3]) > MAX_DEPTH
    ):
        raise ValueError("in-hand pouch correction outside measured search bounds")
    local = np.eye(4)
    local[1:3, 3] = delta[:2]
    if len(delta) == 4:
        local[0, 3] = delta[3]
    local[:3, :3] = Rotation.from_euler("x", delta[2]).as_matrix()
    return nominal @ local


class PrintOccluded(ValueError):
    """Too little artwork, without a conflicting fit."""


class PrintWindow:
    """Keep valid fits across a single missed exposure in one stationary burst."""

    def __init__(self):
        self.samples = []
        self.missing = False
        self.anchor = None

    def observe(self, stamp, q, match):
        q = np.asarray(q, float)
        if self.samples and (stamp <= self.samples[-1]["stamp_ns"]
                             or stamp - self.samples[0]["stamp_ns"] > 450_000_000
                             or not np.all(np.abs(q - self.anchor) <= .005)):
            self.samples.clear()
        if match is None:
            if self.missing:
                self.samples.clear()
            self.missing = True
            return None
        if not self.samples:
            self.anchor = q.copy()
        self.missing = False
        self.samples.append(dict(stamp_ns=stamp, **match))
        if len(self.samples) < 3:
            return None
        try:
            return consensus(self.samples)
        except ValueError:
            self.samples.clear()
            raise


def consensus(samples):
    """Never merge incompatible observations or count a duplicate image twice."""
    if len(samples) < 3 or len({s["stamp_ns"] for s in samples}) != len(samples):
        raise ValueError("need three distinct chest observations")
    a = np.asarray([s["adjustment"] for s in samples], dtype=float)
    if a.shape not in ((len(samples), 3), (len(samples), 4)) or not np.isfinite(a).all():
        raise ValueError("bad in-hand measurements")
    for row in a:
        corrected_grasp(np.eye(4), row)
    if np.any(np.ptp(a, axis=0) > REPEAT_LIMIT[:a.shape[1]]):
        raise ValueError("inconsistent in-hand observations")
    return np.median(a, axis=0).tolist()


def fit_print(model_yz, pixels, camera_from_bag, K, *, depth=False):
    """Intersect rays with the predicted print plane, fitting only observable offsets."""
    bag_from_camera = np.linalg.inv(camera_from_bag)
    origin = bag_from_camera[:3, 3]
    rays = np.linalg.solve(K, np.c_[pixels, np.ones(len(pixels))].T).T
    rays = rays @ bag_from_camera[:3, :3].T
    valid = rays[:, 0] > 0.35
    if origin[0] >= -HALF_THICKNESS or valid.sum() < 12:
        raise ValueError("print is edge-on or behind the gripper")
    rays = rays[valid]
    distance = (-HALF_THICKNESS - origin[0]) / rays[:, 0]
    measured = (origin + rays * distance[:, None])[:, 1:]
    model = np.asarray(model_yz)[valid]
    # Search near the hand. A distant copy of the same print is not the held bag.
    near = (distance > 0.09) & (np.linalg.norm(measured - model, axis=1) < 0.032)
    a, b = model[near], measured[near]
    if len(a) < 12:
        raise ValueError("too few matches near the predicted held pouch")
    fit, mask = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=0.004
    )
    if fit is None or mask is None or int(mask.sum()) < max(12, 0.55 * len(a)):
        raise ValueError("no dominant held print")
    a, b = a[mask.ravel() > 0], b[mask.ravel() > 0]
    if np.ptp(a[:, 0]) < 0.035 or a[:, 1].min() > -0.030 or a[:, 1].max() < 0.030:
        raise ValueError("print features do not span both ends of the pouch")
    scale = np.linalg.norm(fit[:, 0])
    if not 0.92 <= scale <= 1.08:
        raise ValueError("held print scale inconsistent with the grasp plane")
    # Fit a rigid rotation and translation at unit scale. Perspective and
    # folds that cannot be explained by this three-parameter model are rejected.
    rot = fit[:, :2] / scale
    shifts = b - a @ rot.T
    offset = np.median(shifts, axis=0)
    rms = float(np.sqrt(np.mean(np.sum((shifts - offset) ** 2, axis=1))))
    if rms > 0.0035:
        raise ValueError("nonrigid or poorly registered pouch")
    delta = [*offset.tolist(), float(np.arctan2(rot[1, 0], rot[0, 0]))]
    if depth:
        # Use the surveyed physical artwork size to resolve displacement normal to the film.
        # Preserve the taught orientation. Withhold whole artwork patches from the fit.
        from scipy.optimize import least_squares

        uv = np.asarray(pixels)[valid][near][mask.ravel() > 0]
        model3 = np.column_stack((np.full(len(a), -HALF_THICKNESS), a))
        hold = (np.floor(a / .018).astype(int) @ [3, 5]) % 4 == 0
        if hold.sum() < 4 or (~hold).sum() < 9:
            raise ValueError("insufficient independent print patches for push depth")

        def residual(v, take):
            xyz = model3[take] @ Rotation.from_euler("x", v[2]).as_matrix().T + [v[3], *v[:2]]
            camera = xyz @ camera_from_bag[:3, :3].T + camera_from_bag[:3, 3]
            if camera[:, 2].min() <= .08:
                raise ValueError("held print behind camera")
            projected = camera @ K.T
            return (projected[:, :2] / projected[:, 2:] - uv[take]).ravel()

        fit = least_squares(residual, [*delta, 0.], args=(~hold,), loss="soft_l1", f_scale=1.)
        err = np.linalg.norm(residual(fit.x, hold).reshape(-1, 2), axis=1)
        # Reject depth that changes less than the image residual over the allowed correction.
        cov = np.linalg.pinv(fit.jac.T @ fit.jac)
        if (not fit.success or np.linalg.matrix_rank(fit.jac) < 4 or np.quantile(err, .8) > 2.
                or np.sqrt(cov[3, 3]) * max(.5, np.sqrt(np.mean(err**2))) > .003):
            raise ValueError("held print depth is not resolved by this view")
        delta = fit.x.tolist()
    corrected_grasp(np.eye(4), delta)
    return {
        "adjustment": delta,
        "inliers": len(a),
        "rms_mm": round(1000 * rms, 2),
        "scale": round(float(scale), 4),
    }


def print_templates(photo):
    """Artwork coordinates are relative to the film in the studio reference."""
    from geometry import features

    template = cv2.imread(str(photo))
    if template is None:
        raise ValueError("missing pouch print reference")
    for size in (270, 340, 440):
        xy, d = features(
            cv2.resize(template, (size, size), interpolation=cv2.INTER_AREA)
        )
        uv = (xy / size - [0.198, 0.039]) / [0.610, 0.923]
        keep = np.all((uv > [0.02, 0.01]) & (uv < [0.98, 0.99]), axis=1)
        yield 0.5 - uv[keep], d[keep]


def pairs(xy, d, templates):
    for model, desc in templates:
        matches = {}
        for m, n in cv2.BFMatcher().knnMatch(d, desc, k=2):
            if m.distance < 0.77 * n.distance and (
                m.trainIdx not in matches or m.distance < matches[m.trainIdx].distance
            ):
                matches[m.trainIdx] = m
        if len(matches) >= 12:
            yield model[list(matches)], xy[[m.queryIdx for m in matches.values()]]


def print_scale(view, poly, photo):
    """Estimate metric print coordinates once from the same SKU at t0."""
    from geometry import features, points
    from scipy.optimize import least_squares

    xy, desc = features(view[0])
    estimates = []
    for model, pixels in pairs(xy, desc, print_templates(photo)):
        xyz = points(view, pixels)
        inside = np.array(
            [cv2.pointPolygonTest(poly, tuple(pt), True) > 1 for pt in pixels]
        )
        use = (
            inside
            & np.isfinite(xyz).all(axis=1)
            & (xyz[:, 2] > 0.16)
            & (xyz[:, 2] < 1.2)
        )
        if use.sum() < 16:
            continue
        xyz, model = xyz[use], model[use]
        A = np.c_[model, np.ones(len(model))]
        seed = np.linalg.lstsq(A, xyz, rcond=None)[0]

        def residual(x, design=A, observed=xyz):
            return (design @ x.reshape(3, 3) - observed).ravel()

        fit = least_squares(
            residual, seed.ravel(), loss="soft_l1", f_scale=0.004
        ).x.reshape(3, 3)
        good = np.linalg.norm(A @ fit - xyz, axis=1) < 0.012
        if good.sum() < max(16, 0.60 * len(model)) or np.any(
            np.ptp(model[good], axis=0) < [0.35, 0.45]
        ):
            continue
        scale = np.linalg.norm(fit[:2], axis=1)
        if not (0.10 <= scale[0] <= 0.19 and 0.14 <= scale[1] <= 0.24):
            continue
        if abs(fit[0] @ fit[1]) <= 0.2 * np.prod(scale):
            estimates.append(scale)
    if len(estimates) < 2 or np.max(np.ptp(estimates, axis=0)) > 0.012:
        raise ValueError("t0 reference print scale not supported across template sizes")
    return np.median(estimates, axis=0).tolist()


class HeldPrint:
    def __init__(self, photo, background, chest):
        self.background = cv2.GaussianBlur(background, (5, 5), 0)
        self.K = np.asarray(chest["K"])
        self.camera_from_base = np.linalg.inv(chest["base_from_chest"])
        scale = np.asarray(chest["print_scale_m"], dtype=float)
        if scale.shape != (2,) or not (
            0.10 <= scale[0] <= 0.19 and 0.14 <= scale[1] <= 0.24
        ):
            raise ValueError("invalid t0 print scale")
        self.templates = [(model * scale, d) for model, d in print_templates(photo)]

    def measure(self, image, base_from_bag, *, depth=False):
        from geometry import features

        # The stationary rear bag has the same artwork. Exclude unchanged
        # pixels before matching, then check the held instance in the hand frame.
        xy, d = features(image)
        diff = cv2.absdiff(self.background, cv2.GaussianBlur(image, (5, 5), 0)).max(
            axis=2
        )
        changed = cv2.boxFilter((diff > 26).astype("f4"), -1, (9, 9))
        x, y = xy.astype(int).T
        take = changed[y, x] > 0.35
        xy, d = xy[take], d[take]
        if len(xy) < 12:
            raise PrintOccluded("no changed held print")
        camera_from_bag = self.camera_from_base @ base_from_bag
        candidates, metric = [], []
        reason = None
        for yz, pixels in pairs(xy, d, self.templates):
            try:
                planar = fit_print(yz, pixels, camera_from_bag, self.K)
                candidates.append(planar)
                if depth:
                    metric.append(fit_print(yz, pixels, camera_from_bag, self.K, depth=True))
            except ValueError as exc:
                reason = str(exc)
        if len(metric) >= 2:
            candidates = metric
        if not candidates:
            if reason is None:
                raise PrintOccluded("no changed held print near the gripper")
            raise ValueError(reason)
        if np.any(
            np.ptp([a["adjustment"] for a in candidates], axis=0)
            > REPEAT_LIMIT[:len(candidates[0]["adjustment"])]
        ):
            raise ValueError("ambiguous held print across template scales")
        return max(candidates, key=lambda row: row["inliers"])
