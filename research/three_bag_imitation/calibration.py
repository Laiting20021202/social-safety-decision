"""Register two color-aligned D415 depth images using the foam deck and its two back recesses."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def deck_plane(depth_mm, K, bounds):
    x0, y0, x1, y1 = bounds
    yy, xx = np.mgrid[y0:y1:3, x0:x1:3]
    z = depth_mm[yy, xx].astype(float) * 0.001
    pts = np.stack(
        [(xx - K[0, 2]) * z / K[0, 0], (yy - K[1, 2]) * z / K[1, 1], z], axis=-1
    )
    pts = pts[(z > 0.18) & (z < 0.90)]
    if len(pts) < 100:
        raise ValueError("Too little valid D415 depth on the foam deck")
    rng = np.random.default_rng(31)
    best = np.empty((0, 3))
    for _ in range(80):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        n /= max(np.linalg.norm(n), 1e-12)
        inside = pts[np.abs((pts - a) @ n) < 0.003]
        if len(inside) > len(best):
            best = inside
    if len(best) < 0.55 * len(pts):
        raise ValueError("Deck plane is ambiguous")
    centre = np.mean(best, axis=0)
    normal = np.linalg.svd(best - centre, full_matrices=False)[2][-1]
    return centre, normal if normal @ centre < 0 else -normal


def recess(grey, xy):
    x, y = xy
    tile = np.uint8(grey[y - 29 : y + 30, x - 31 : x + 32] < 28)
    contours = cv2.findContours(tile, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("No dark recess in selected deck region")
    m = cv2.moments(max(contours, key=cv2.contourArea))
    if not 95 < m["m00"] < 1150:
        raise ValueError("Deck recess not identifiable")
    return np.array([x - 31 + m["m10"] / m["m00"], y - 29 + m["m01"] / m["m00"]])


def local_landmarks(rgb, depth, K, plane_roi, holes):
    centre, n = deck_plane(depth, K, plane_roi)
    grey = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    points = []
    for xy in holes:
        ray = np.linalg.solve(K, np.r_[recess(grey, xy), 1.0])
        points.append(ray * ((n @ centre) / (n @ ray)))
    row = points[0] - points[1]
    row -= n * (row @ n)
    spacing = np.linalg.norm(row)
    row /= spacing
    return np.column_stack([np.cross(row, n), row, n]), np.mean(points, axis=0), spacing


def fixed_left(folder, row, info, chest):
    # Image search regions are for the two fixed lab camera mounts at 640x360.
    # The first correspondence is the shelf recess closer to the left camera.
    views = []
    for name, roi, holes in [
        ("chest", (305, 237, 550, 355), [(379, 281), (575, 274)]),
        ("left", (285, 203, 430, 346), [(301, 318), (307, 219)]),
    ]:
        v = row["views"][name]
        img = cv2.imread(str(folder / v["rgb"]))
        depth = cv2.imread(str(folder / v["depth"]), cv2.IMREAD_UNCHANGED)
        if depth.shape != (360, 640):
            raise ValueError("Camera resolution differs from surveyed rig")
        views.append(
            local_landmarks(
                img, depth, np.array(info[name]["k"]).reshape(3, 3), roi, holes
            )
        )
    (A, x, da), (B, y, db) = views
    if abs(da - db) > 0.014:
        raise ValueError("Cross-view landmark spacing disagrees")
    rel = np.eye(4)
    rel[:3, :3] = A @ B.T
    rel[:3, 3] = x - rel[:3, :3] @ y
    return chest @ rel, abs(da - db)


def fit_left(episodes, chest):
    transforms = []
    residuals = []
    for episode in episodes:
        import json

        folder = episode["folder"]
        info = json.loads((folder / "camera.json").read_text())
        idx = episode["events"][0][0] - 30
        T, residual = fixed_left(folder, episode["rows"][idx], info, chest)
        transforms.append(T)
        residuals.append(residual)
    mats = np.array(transforms)
    avg = np.eye(4)
    avg[:3, :3] = Rotation.from_matrix(mats[:, :3, :3]).mean().as_matrix()
    avg[:3, 3] = np.median(mats[:, :3, 3], axis=0)
    return dict(
        left_base_from_optical=avg.tolist(),
        recess_spacing_residual_m=residuals,
        left_translation_repeatability_m=np.linalg.norm(
            mats[:, :3, 3] - avg[:3, 3], axis=1
        ).tolist(),
        left_calibration="Two matched foam recesses and independently fitted depth planes, anchored to the chest survey.",
    )
