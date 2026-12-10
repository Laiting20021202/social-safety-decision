"""Independent wrist feature resection for recorded RGB pairs, without drive authority."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import features, matches
from rgb_start import color
from itertools import combinations


def measured_seed():
    # Approximate plate/column and motor/hand origins only for initialization.
    chest, wrist = np.eye(4), np.eye(4)
    c = np.sqrt(.5)
    chest[:3, :3] = [[0, -c, c], [-1, 0, 0], [0, -c, -c]]
    chest[:3, 3] = [.045, 0, .60]  # x from the earlier chest survey
    wrist[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    wrist[0, 3] = .10
    return chest, wrist


def image_features(row):
    with np.load(row["folder"] / "data.npz", allow_pickle=False) as data:
        return features(color(data, "fixed_left")[0])


def mutual(a, b):
    reverse = matches(b, a)
    return [(i, j) for i, j in matches(a, b).items() if reverse.get(j) == i]


def landmark(p, pixels):
    """Homogeneous multi-view triangulation with a check on every observation."""
    eq = (pixels[:, :, None] * p[:, 2:3] - p[:, :2]).reshape(-1, 4)
    point = np.linalg.svd(eq, full_matrices=False)[2][-1]
    if abs(point[3]) < 1e-10:
        return None
    point /= point[3]
    projected = p @ point
    if not np.isfinite(projected).all() or not ((projected[:, 2] >= .12)
                                                 & (projected[:, 2] <= 1.5)).all():
        return None
    error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - pixels, axis=1)
    return point[:3] if error.max() <= 1.75 else None


def reference_map(train, hand):
    """Fit one point to four or more independent wrist views, excluding query frames."""
    views = list(map(image_features, train))
    poses = np.stack([row["h"] @ hand for row in train])
    projections = np.stack([r["ks"] for r in train]) @ np.linalg.inv(poses)[:, :3]
    links = {}
    for i, j in combinations(range(len(train)), 2):
        pairs = mutual(views[i][1], views[j][1])
        links[i, j] = dict(pairs)
        links[j, i] = {b: a for a, b in pairs}
    refs = []
    for i, (x, a) in enumerate(views):
        ids, xyz = [], []
        for index, pixel in enumerate(x):
            obs = {j: y[links[i, j][index]] for j, (y, _) in enumerate(views)
                   if i != j and index in links[i, j]}
            obs[i] = pixel
            if len(obs) < 4:
                continue
            centers = poses[list(obs), :3, 3]
            if np.linalg.norm(centers[:, None] - centers, axis=2).max() < .03:
                continue
            point = landmark(projections[list(obs)], np.array(list(obs.values())))
            if point is not None:
                ids.append(index)
                xyz.append(point)
        if len(ids) >= 2:
            refs.append((a[ids], np.array(xyz)))
    return refs


def localize(row, refs, hand):
    y, b = image_features(row)
    points = {}
    for a, xyz in refs:
        for i, j in mutual(a, b):
            points.setdefault(j, []).append(xyz[i])
    pairs = [(np.median(v, axis=0), y[i]) for i, v in points.items()
             if len(v) >= 2 and np.linalg.norm(np.ptp(v, axis=0)) <= .010]
    if len(pairs) < 16:
        raise ValueError("Insufficient independent wrist correspondences")
    p, u = map(np.array, zip(*pairs))
    k = row["ks"]
    ok, r, t, idx = cv2.solvePnPRansac(p, u, k, None, iterationsCount=300,
                                        reprojectionError=2., confidence=.999)
    if not ok or idx is None or len(idx) < max(16, len(p) * .8):
        raise ValueError("Unstable wrist localization")
    p, u = p[idx.ravel()], u[idx.ravel()]
    r, t = cv2.solvePnPRefineLM(p, u, k, None, r, t)
    optical = np.eye(4)
    optical[:3, :3], optical[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    if np.min(p @ optical[2, :3] + optical[2, 3]) <= 0:
        raise ValueError("Landmark behind wrist")
    delta = optical @ row["h"] @ hand
    spread = np.linalg.svd(p - p.mean(0), compute_uv=False)[2] / np.sqrt(len(p))
    stats = dict(inliers=len(p), depth_spread_mm=1000 * spread,
                 image_span_px=float(np.ptp(u, axis=0).min()),
                 correction_mm=1000 * np.linalg.norm(delta[:3, 3]),
                 correction_deg=np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
    return np.linalg.inv(optical @ row["h"]), stats
