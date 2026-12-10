"""A three-class student on descriptors already produced by Temporal MASt3R."""

import numpy as np
from scipy.special import softmax
from sim3d.temporal_pair import FEATURE_DIM


def feature_pixels(labels, uv):
    """Sample a reference mask on the exact rectification grid."""
    v = np.rint(uv).astype(int)
    height, width = labels.shape[-2:]
    x, y = v[..., 0], v[..., 1]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = labels[
        np.arange(len(labels))[:, None, None],
        np.clip(y, 0, height - 1),
        np.clip(x, 0, width - 1),
    ]
    return np.where(inside, result, 255)


def fit(x, labels):
    """Fit a class-balanced shallow semantic head. The geometric encoder stays frozen."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    x = np.asarray(x, float)
    labels = np.asarray(labels, int)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM or len(x) != len(labels):
        raise ValueError("Expected labeled shared MASt3R features")
    counts = np.bincount(labels, minlength=3)
    if len(counts) != 3 or (counts < 20).any() or not np.isfinite(x).all():
        raise ValueError("Missing semantic supervision")
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.02)
    x = np.c_[(x - center) / scale, np.ones(len(x))]
    rows = np.arange(len(x))
    weights = 1 / (3 * counts[labels])
    hidden = 64
    root = (FEATURE_DIM + 1) * hidden
    regularization = 0.0005

    def loss(flat):
        first = flat[:root].reshape(FEATURE_DIM + 1, hidden)
        last = flat[root:].reshape(hidden + 1, 3)
        activations = np.tanh(x @ first)
        z = np.c_[activations, np.ones(len(activations))]
        logits = z @ last
        value = np.dot(weights, logsumexp(logits, axis=1) - logits[rows, labels])
        residual = softmax(logits, axis=1)
        residual[rows, labels] -= 1
        residual *= weights[:, None]
        last_grad = z.T @ residual
        first_grad = x.T @ ((residual @ last[:-1].T) * (1 - activations**2))
        grad = np.r_[first_grad.ravel(), last_grad.ravel()] + regularization * flat
        return float(value + 0.5 * regularization * (flat * flat).sum()), grad

    init = np.random.default_rng(24).normal(0, 0.05, root + (hidden + 1) * 3)
    result = minimize(loss, init, method="L-BFGS-B", jac=True, options={"maxiter": 180})
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError(f"Shared semantic student failed to fit: {result.message}")
    return {
        "center": center,
        "scale": scale,
        "hidden": result.x[:root].reshape(FEATURE_DIM + 1, hidden),
        "weights": result.x[root:].reshape(hidden + 1, 3),
    }


def predict(features, weights):
    x = (np.asarray(features) - weights["center"]) / weights["scale"]
    h = weights["hidden"]
    activations = np.tanh(x @ h[:-1] + h[-1])
    w = weights["weights"]
    return softmax(activations @ w[:-1] + w[-1], axis=-1)


def usable_mask(features, weights):
    """The optical calibration may place padded samples outside the input image."""
    p = predict(features["descriptors"], weights)
    uv = features["image_uv"]
    valid = ((uv >= 0) & (uv < [640, 360])).all(axis=-1)
    return np.where(valid, p.argmax(-1), 255).astype(np.uint8)


def pose_update(observed, predicted, *, maximum_m=0.025, noise_m=0.004):
    """A bounded target translation after a corroborated three-dimensional fit."""
    update = np.asarray(observed, float) - np.asarray(predicted, float)
    if update.shape != (3,) or not np.isfinite(update).all():
        raise ValueError("Missing metric pouch position")
    distance = float(np.linalg.norm(update))
    if distance > maximum_m:
        raise ValueError("Pouch shift exceeds the local replan envelope")
    return update if distance >= noise_m else np.zeros(3)


def pouch_features(frame, pouch, hand):
    """Keep measured pouch returns only. No pixels behind hand silhouettes."""
    selected = feature_pixels(pouch.astype(bool) & ~hand.astype(bool), frame["image_uv"]) == 1
    xyz = frame["pointmap_base"]
    confidence = frame["point_confidence"]
    valid = selected & np.isfinite(xyz).all(axis=-1) & np.isfinite(confidence) & (confidence > 1.)
    return xyz[valid].copy()


def print_search(memory, stamp, q, prior, views, masks, hand):
    """Reproject recent Temporal support as a search region for a *new* RGB fit."""
    import cv2
    from sim3d.dual_world import project

    if memory is None or masks is None or hand.any():
        return None
    previous, joints, points = memory
    if not (0 < stamp - previous <= 1_000_000_000 and
            np.all(np.abs(joints[:15] - q[:15]) <= .005)):
        return None
    local = (points - prior[:3, 3]) @ prior[:3, :3]
    near = points[np.all(abs(local) <= [.045, .10, .125], axis=1)]
    if len(near) < 12:
        return None
    result = np.array(masks, dtype=bool, copy=True)
    for view, region in zip(views, result, strict=True):
        uv, z = project(near, view)
        h, w = region.shape
        visible = (z > .14) & np.all((uv >= 0) & (uv < [w-1, h-1]), axis=1)
        if visible.sum() < 12:
            continue
        overlay = np.zeros((h, w), "u1")
        x, y = np.rint(uv[visible]).astype(int).T
        overlay[y, x] = 1
        region |= cv2.dilate(overlay, np.ones((11, 11), "u1")).astype(bool)
    return result if np.any(result != masks) else None
