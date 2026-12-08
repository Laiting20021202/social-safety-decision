"""Geometry for stationary, paired D415 snapshots. SI units, optical Z, source-to-parent matrices."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from capture import CAMERAS, PAIR_NS


def rigid(t):
    t = np.array(t, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(t[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError("invalid optical transform")
    return t


def project(t, pts):
    return pts @ t[:3, :3].T + t[:3, 3]


def at_exposure(names, before, after, stamp):
    from wire import BUS

    if (
        sorted(names) != sorted(n for group in BUS.values() for n in group)
        or before.shape != (16, 2)
        or after.shape != before.shape
        or not np.isfinite([before, after]).all()
        or not np.isfinite(stamp)
    ):
        raise ValueError("bad or incomplete encoder interval")
    dt = (after[:, 0] - before[:, 0]) * 1e-9
    if (
        np.min(dt) <= 0
        or np.max(dt) > 0.235
        or np.any(before[:, 0] > stamp)
        or np.any(after[:, 0] < stamp)
        or np.ptp(before[:, 0]) > 10e6
        or np.ptp(after[:, 0]) > 10e6
    ):
        raise ValueError("encoder readings do not closely bracket exposure")
    delta = after[:, 1] - before[:, 1]
    if np.any(abs(delta) > [0.0005 if "finger" in n else 0.006 for n in names]):
        raise ValueError("arms moved during stationary measurement")
    return dict(zip(names, before[:, 1] + delta * (stamp - before[:, 0]) / (dt * 1e9)))


def same_wrist_pose(a, b):
    return (np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.012
            and np.linalg.norm(a[:3, :3] - b[:3, :3]) < 0.09)


def wrist_pose(model, q, hand_from_camera):
    frames = model.frames(q)
    base_from_hand = np.linalg.solve(frames["openarm_body_link0"], frames["openarm_left_hand"])
    return rigid(base_from_hand @ rigid(hand_from_camera))


def decode(data, name, *, paired=True):
    if str(data[name + "_serial"]) != CAMERAS[name]:
        raise ValueError("wrong physical camera")
    ts = data[name + "_stamps"]
    if ts.shape != (3,) or not np.isfinite(ts).all() or min(ts) <= 0 or np.ptp(ts) > 25_000_000:
        raise ValueError("misaligned color, calibration or depth")
    if paired and abs(data["camera1_stamps"][0] - data["fixed_left_stamps"][0]) > PAIR_NS:
        raise ValueError("unsynchronized camera pair")
    k, dist = data[name + "_K"], data[name + "_D"]
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.isfinite(dist).all()
        or str(data[name + "_model"]) not in ("plumb_bob", "rational_polynomial")
    ):
        raise ValueError("invalid camera calibration")
    img = cv2.imdecode(data[name + "_jpeg"], 1)
    z = cv2.imdecode(data[name + "_depth"], -1)
    if (
        img is None
        or z is None
        or z.dtype != np.uint16
        or img.shape[:2] != z.shape
        or list(z.shape) != list(data[name + "_size"])
    ):
        raise ValueError("invalid aligned color/depth")
    if np.any(dist):
        mx, my = cv2.initUndistortRectifyMap(k, dist, None, k, z.shape[::-1], cv2.CV_32FC1)
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        z = cv2.remap(z, mx, my, cv2.INTER_NEAREST)
    return img, z * 0.001, k


def points(view, uv):
    _, z, k = view
    x, y = np.rint(uv).astype(int).T
    depths = z[y.clip(0, len(z) - 1), x.clip(0, z.shape[1] - 1)]
    return (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T) * depths[:, None]


def fit(a, b):
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    t = np.eye(4)
    vt[-1] *= np.linalg.det(vt.T @ u.T)
    t[:3, :3] = vt.T @ u.T
    t[:3, 3] = b.mean(0) - t[:3, :3] @ a.mean(0)
    return t


def registration(a, b):
    """Estimate camera-to-camera pose and check spatially held-out correspondences."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 18 or a.shape != b.shape or not np.isfinite([a, b]).all():
        raise ValueError("insufficient common RGB-D features")
    _, ix = np.unique(np.rint(a / 0.006).astype(int), axis=0, return_index=True)
    a, b = a[ix], b[ix]
    hold = (np.floor(a / 0.025).astype(int) @ [7, 3, 11]) % 4 == 0
    train = np.flatnonzero(~hold)
    if len(train) < 12 or hold.sum() < 5:
        raise ValueError("insufficient independent texture")
    rng = np.random.default_rng(518)
    best = np.zeros(len(a), bool)
    for _ in range(280):
        sel = rng.choice(train, 3, replace=False)
        t = fit(a[sel], b[sel])
        use = (np.linalg.norm(project(t, a) - b, axis=1) < 0.009) & ~hold
        if use.sum() > best.sum():
            best = use
    if best.sum() < 12 or best.sum() < 0.45 * len(train):
        raise ValueError("ambiguous stereo match")
    t = fit(a[best], b[best])
    residual = np.linalg.norm(project(t, a[hold]) - b[hold], axis=1)
    if (
        np.quantile(residual, 0.8) > 0.015
        or np.linalg.svd(a[best] - a[best].mean(0), compute_uv=False)[1] / np.sqrt(best.sum()) < 0.018
    ):
        raise ValueError("stereo holdout or feature spread failed")
    return rigid(t), dict(
        train=int(best.sum()),
        holdout=int(hold.sum()),
        holdout_p80_mm=round(1000 * np.quantile(residual, 0.8), 2),
    )


def features(img):
    sift = cv2.SIFT_create(nfeatures=2400, contrastThreshold=0.018)
    kp, desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    if desc is None or len(desc) < 3:
        raise ValueError("not enough visual texture")
    return np.array([k.pt for k in kp]), desc


def matches(a, b):
    return {
        x.queryIdx: x.trainIdx
        for x, y in cv2.BFMatcher().knnMatch(a, b, k=2)
        if x.distance < 0.74 * y.distance
    }


def stereo(wrist, chest):
    x, a = features(wrist[0])
    y, b = features(chest[0])
    ab, ba = matches(a, b), matches(b, a)
    ids = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    if len(ids) < 18:
        raise ValueError(f"only {len(ids)} common features")
    i, j = np.array(ids).T
    xyz, other = points(wrist, x[i]), points(chest, y[j])
    keep = (xyz[:, 2] > 0.16) & (other[:, 2] > 0.16) & (xyz[:, 2] < 1.6) & (other[:, 2] < 1.6)
    return registration(xyz[keep], other[keep])


def mount_from_views(records):
    """Estimate both fixed transforms using C_W = inv(B_C) B_H H_W. Last two poses are held out."""
    from scipy.optimize import least_squares

    if len(records) < 6:
        raise ValueError("need four fitting and two held-out paired observations")
    pairs = [(rigid(h), rigid(w)) for h, w in records]
    train = pairs[:-2]
    rotations = np.array(
        [Rotation.from_matrix(h[:3, :3] @ train[0][0][:3, :3].T).as_rotvec() for h, _ in train]
    )
    if np.linalg.svd(rotations, compute_uv=False)[1] < 0.18:
        raise ValueError("need independent rotations about two axes")

    def matrix(x):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
        m[:3, 3] = x[3:]
        return m

    def vec(t):
        return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]

    def residual(x, observations):
        base, hand = matrix(x[:6]), matrix(x[6:])
        return np.array([vec(np.linalg.solve(base @ w, h @ hand)) for h, w in observations])

    init = np.r_[vec(train[0][0] @ np.linalg.inv(train[0][1])), np.zeros(6)]
    sol = least_squares(lambda x: residual(x, train).ravel(), init, max_nfev=800)
    errors = residual(sol.x, pairs)
    angles = np.rad2deg(np.linalg.norm(errors[:, :3], axis=1))
    mm = 1000 * np.linalg.norm(errors[:, 3:], axis=1)
    if not sol.success or not np.isfinite(errors).all() or max(angles) > 2 or max(mm) > 15:
        raise ValueError("mount fit or held-out pose failed")
    return dict(
        base_from_chest=matrix(sol.x[:6]).tolist(),
        hand_from_wrist=matrix(sol.x[6:]).tolist(),
        errors_mm=mm.tolist(),
        errors_deg=angles.tolist(),
        independent_metrology=False,
    )
