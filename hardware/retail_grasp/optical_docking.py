"""Relocalize the two external RGB-D views against rigid shelf texture and measured depth."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def transform(pose, xyz):
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def separation(a, b):
    return (
        np.linalg.norm(a[:3, 3] - b[:3, 3]),
        np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()),
    )


def features(bgr, mask=None):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1250, contrastThreshold=0.018)
    keys, desc = sift.detectAndCompute(gray, mask)
    if desc is None:
        raise ValueError("no rigid shelf features visible")
    uv = np.asarray([v.pt for v in keys])
    return desc, uv


def camera_pose(uv, target, k):
    # Hold out whole texture cells before pose fitting, including both shelf surfaces.
    _, unique = np.unique(np.rint(target / 0.004).astype(int), axis=0, return_index=True)
    uv, target = uv[unique], target[unique]
    cells = np.floor(target / 0.022).astype(int)
    hold = (cells @ [17, 11, 7]) % 3 == 0
    if hold.sum() < 6 or (~hold).sum() < 10:
        raise ValueError("insufficient independent shelf texture")
    ok, rvec, tvec, indices = cv2.solvePnPRansac(
        target[~hold],
        uv[~hold],
        k,
        None,
        iterationsCount=160,
        reprojectionError=2.4,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or len(indices) < 10 or len(indices) < 0.45 * (~hold).sum():
        raise ValueError("reference texture disagrees with this shelf")
    keep = np.flatnonzero(~hold)[indices.ravel()]
    rvec, tvec = cv2.solvePnPRefineLM(target[keep], uv[keep], k, None, rvec, tvec)
    projected, _ = cv2.projectPoints(target, rvec, tvec, k, None)
    check = np.linalg.norm(projected[:, 0] - uv, axis=1) < 2.7
    good = hold & check
    if (
        good.sum() < 5
        or good.sum() < 0.6 * hold.sum()
        or np.linalg.svd(target[good] - target[good].mean(0), compute_uv=False)[1] / np.sqrt(good.sum())
        < 0.014
    ):
        raise ValueError("independent shelf texture is ambiguous")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    if np.any(transform(T, target[good])[:, 2] <= 0.12):
        raise ValueError("shelf pose is behind the camera")
    return np.linalg.inv(T), int(len(keep)), int(good.sum())


def deck_check(mm, k, pose, deck, board):
    # Independently test aligned depth across the deck. Both cameras can see
    # the foam even where the left D415 gets little IR return from the backboard.
    v, u = np.mgrid[0 : mm.shape[0] : 5, 0 : mm.shape[1] : 5]
    rays = (
        np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)
        @ pose[:3, :3].T
    )
    depth = (deck - pose[2, 3]) / np.where(rays[:, :, 2] < -0.09, rays[:, :, 2], np.nan)
    hit = rays * depth[:, :, None] + pose[:3, 3]
    measured = mm[::5, ::5].astype(float) * 0.001
    footprint = (
        (hit[:, :, 0] > board - 0.19)
        & (hit[:, :, 0] < board - 0.04)
        & (hit[:, :, 1] > -0.28)
        & (hit[:, :, 1] < -0.07)
    )
    valid = footprint & (measured > 0.15)
    residual = (measured - depth) * rays[:, :, 2]
    agree = valid & (abs(residual) < 0.012)
    if (
        agree.sum() < 60
        or agree.sum() < 0.46 * valid.sum()
        or np.ptp(hit[:, :, 0][agree]) < 0.09
        or np.ptp(hit[:, :, 1][agree]) < 0.12
    ):
        raise ValueError("shelf deck is occluded or its depth disagrees with the texture pose")
    return float(np.quantile(abs(residual[agree]), 0.8))


class ShelfReference:
    def __init__(self, dat):
        self.data = dat
        self.matchers = {}
        for name in ("chest", "left"):
            m = cv2.BFMatcher(cv2.NORM_L2)
            m.add([dat[name + "_desc"].astype("f4")])
            m.train()
            self.matchers[name] = m

    def locate(self, name, bgr, mm, k):
        desc, uv = features(bgr)
        pairs = self.matchers[name].knnMatch(desc, k=2)
        selected = {}
        for pair in pairs:
            if len(pair) != 2:
                continue
            first, second = pair
            if first.distance >= 0.76 * second.distance:
                continue
            previous = selected.get(first.trainIdx)
            if previous is None or previous.distance > first.distance:
                selected[first.trainIdx] = first
        indices = list(selected)
        query = [selected[i].queryIdx for i in indices]
        T, n, h = camera_pose(uv[query], self.data[name + "_xyz"][indices], k)
        err = deck_check(mm, k, T, *self.data["planes"])
        return T, err, n, h


def shelf_mask(name, shape):
    # Interior of the recorded empty backboard and deck; excludes the workstation, feed and people.
    polygons = {
        "chest": [
            [(191, 16), (624, 14), (608, 185), (299, 207), (193, 194)],
            [(320, 238), (622, 233), (626, 348), (324, 348)],
        ],
        "left": [
            [(66, 61), (251, 12), (253, 174), (175, 318), (100, 336)],
            [(284, 208), (412, 213), (446, 327), (284, 333)],
        ],
    }
    mask = np.zeros(shape, "u1")
    for label, poly in enumerate(polygons[name], start=1):
        cv2.fillPoly(mask, [np.asarray(poly, "i4")], label)
    return mask


def make_reference(folder, index, fixture):
    import json

    data = {}
    cameras = json.loads((folder / "camera.json").read_text())
    record = json.loads((folder / "frames.jsonl").read_text().splitlines()[index])
    for name in ("chest", "left"):
        view = record["views"][name]
        bgr = cv2.imread(str(folder / view["rgb"]))
        mm = cv2.imread(str(folder / view["depth"]), -1)
        if mm.shape != (360, 640):
            raise ValueError("expected recorded 640 x 360 D415")
        seed = np.asarray(fixture[name + "_base_from_optical"])
        mask = shelf_mask(name, mm.shape)
        desc, uv = features(bgr, mask)
        k = np.array(cameras[name]["k"]).reshape(3, 3)
        region = mask[tuple(np.rint(uv).astype(int).T[::-1])]
        deck, board = fixture["deck_z_m"], fixture["board_x_m"]
        rays = np.c_[(uv - k[:2, 2]) / np.diag(k)[:2], np.ones(len(uv))] @ seed[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            path = np.where(region == 1, (board - seed[0, 3]) / rays[:, 0], (deck - seed[2, 3]) / rays[:, 2])
        pts = rays * path[:, None] + seed[:3, 3]
        # The plane intersection supplies missing reference depth on grazing views.
        # In the live fit a separate metric deck test is always required.
        keep = (
            (path > 0.18)
            & (path < 1.15)
            & (pts[:, 1] > -0.38)
            & (pts[:, 1] < 0.20)
            & (pts[:, 2] < deck + 0.37)
        )
        if keep.sum() < 36:
            raise ValueError(f"{name} reference needs more shelf texture, got {keep.sum()}")
        data[name + "_desc"] = desc[keep].astype("u1")
        data[name + "_xyz"] = pts[keep].astype("f4")
        data["planes"] = np.array([deck, board])
        data[name + "_seed"] = seed
    return data


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("frame", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    data = make_reference(args.session, args.frame, json.loads(args.fixture.read_text()))
    np.savez_compressed(args.output, **data)
    print({c: len(data[c + "_xyz"]) for c in ("chest", "left")})
