"""Fit fixed chest and wrist optical transforms using RGB tracks and measured FK."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform(x):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    m[:3, 3] = x[3:]
    return m


def vector(m):
    return np.r_[Rotation.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]]


def rays(uv, k):
    return np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T


def fit(train, chest, wrist):
    """Eliminate one range per fixed chest track. No per-frame FK corrections."""
    hands = np.stack([row["h"] for row in train])
    k, ks = train[0]["k"], train[0]["ks"]
    if any(not np.allclose(row["k"], k) or not np.allclose(row["ks"], ks)
           for row in train):
        raise ValueError("Changed RGB intrinsics")
    a, b = [np.vstack([row[key] for row in train]) for key in ("a", "b")]
    index = np.repeat(np.arange(len(train)), [len(row["a"]) for row in train])
    # Mutual nearest matches to an existing chest landmark. A duplicated SIFT
    # orientation in one frame must not count as another camera observation.
    landmarks, observations = [], []
    for i in range(len(train)):
        ids = np.flatnonzero(index == i)
        pixels = a[ids]
        existing = len(landmarks)
        if existing:
            dist, nearest = cKDTree(landmarks).query(pixels)
            reverse = cKDTree(pixels).query(landmarks)[1]
        for j, xy in enumerate(pixels):
            if existing and dist[j] < 1.0:
                if reverse[nearest[j]] == j:
                    observations.append((ids[j], nearest[j]))
            else:
                observations.append((ids[j], len(landmarks)))
                landmarks.append(xy)
    ids, groups = np.asarray(observations).T
    shared = np.bincount(groups)[groups] >= 2
    ids, groups = ids[shared], groups[shared]
    tracks, groups = np.unique(groups, return_inverse=True)
    if len(tracks) < 50 or len(ids) < 200 or min(np.bincount(index[ids], minlength=len(train))) < 16:
        raise ValueError(f"Insufficient shared RGB tracks ({len(tracks)} points, {len(ids)} observations)")
    chest_rays = rays(np.asarray(landmarks)[tracks], k)[groups]
    side = rays(b[ids], ks)
    view = index[ids]

    def residual(x):
        relative = np.linalg.inv(hands @ transform(x[6:])) @ transform(x[:6])
        u = (relative[view, :3, :3] @ chest_rays[..., None])[..., 0]
        t = relative[view, :3, 3]
        slope = u[:, :2] - side[:, :2] * u[:, 2:]
        offset = t[:, :2] - side[:, :2] * t[:, 2:]
        denom = np.bincount(groups, (slope * slope).sum(1))
        if min(denom) < 1e-10:
            raise ValueError("Degenerate RGB rays")
        distance = -np.bincount(groups, (slope * offset).sum(1)) / denom
        p = (u * distance[groups, None] + t) @ ks.T
        return (p[:, :2] / p[:, 2:] - b[ids]).ravel()

    start = np.r_[vector(chest), vector(wrist)]
    result = least_squares(residual, start, loss="soft_l1", f_scale=1, max_nfev=150)
    if not result.success or np.linalg.matrix_rank(result.jac) != 12:
        raise ValueError("FK/RGB joint fit is underconstrained")

    def p90(residuals):
        errors = np.linalg.norm(residuals.reshape(-1, 2), axis=1)
        return [float(np.percentile(errors[view == i], 90)) for i in range(len(train))]

    stats = dict(tracks=len(tracks), observations=len(ids),
                 initial_p90_px=p90(residual(start)), p90_px=p90(result.fun))
    return transform(result.x[:6]), transform(result.x[6:]), stats
