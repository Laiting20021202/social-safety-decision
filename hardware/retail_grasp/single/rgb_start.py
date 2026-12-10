"""RGB-only initial pointmap. Display scale cannot enter the motion planner."""

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import station
from capture import CAMERAS, PAIR_NS
from geometry import at_exposure, features, wrist_pose
from live_view import unpack


def color(data, name):
    if any(key.endswith("_depth") for key in data):
        raise ValueError("The active route accepts RGB-only captures")
    stamp = data[name + "_stamps"]
    if (
        stamp.shape != (2,)
        or stamp.min() <= 0
        or np.ptp(stamp) > 25_000_000
        or str(data[name + "_serial"]) != CAMERAS[name]
    ):
        raise ValueError("RGB exposure, serial or calibration mismatch")
    k, d = data[name + "_K"], data[name + "_D"]
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or str(data[name + "_model"]) not in ("plumb_bob", "rational_polynomial")
    ):
        raise ValueError("Invalid camera intrinsics")
    im = cv2.imdecode(data[name + "_jpeg"], 1)
    if im is None or not np.array_equal(data[name + "_size"], im.shape[:2]):
        raise ValueError("Missing or mismatched RGB")
    return (cv2.undistort(im, k, d) if np.any(d) else im), k


def initial(folder):
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        im, k = color(data, "camera1")
    try:
        output = subprocess.check_output(
            [*station.gpu_command(folder), station.IMAGE, "--rgb-init"],
            stderr=subprocess.STDOUT,
            timeout=90,
        )
    except subprocess.CalledProcessError as exc:
        if b"out of memory" in exc.output.lower():
            raise ValueError(
                "Temporal MASt3R 顯示記憶體不足，請先關閉獨立的預覽工作。"
            ) from exc
        raise ValueError(exc.output.decode(errors="replace")[-800:]) from exc
    line = next(
        (line for line in output.splitlines() if line.startswith(b"RGB_INITIAL ")), None
    )
    if line is None:
        raise ValueError("No Temporal RGB initialization")
    item = json.loads(line.split(b" ", 1)[1])
    z = np.frombuffer(unpack(item["relative_z"], 120 * 160 * 4), "<f4").reshape(
        120, 160
    )
    # Map the network's working view back onto the undistorted RGB grid.
    mx, my = cv2.initUndistortRectifyMap(
        np.asarray(item["K"]), None, None, k, im.shape[1::-1], cv2.CV_32FC1
    )
    relative = cv2.remap(z, mx / 2, my / 2, cv2.INTER_NEAREST)
    if not np.isfinite(relative).all() or np.count_nonzero(relative) <= 200:
        raise ValueError("Invalid relative reconstruction")
    np.savez_compressed(
        folder / "relative-scene.npz",
        relative_z=relative,
        K=k,
        capture_sha256=station.digest(folder / "data.npz"),
        motion_authority=False,
    )
    return im, relative, k


def registered(folder):
    """Resolve metric scale only through independent calibrated RGB triangulation."""
    from hand_observe import calibrated

    from sim3d.stereo import triangulate

    mount = os.environ.get("OPENARM_RGB_MOUNT")
    if not mount:
        raise ValueError(
            "缺少已驗證的雙鏡外參 OPENARM_RGB_MOUNT。保留純 RGB 預覽，不啟動實機。"
        )
    model, base, hand = calibrated(Path(mount), folder / "native.urdf")
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        im, k = color(data, "camera1")
        side, ks = color(data, "fixed_left")
        t = int(data["fixed_left_stamps"][0])
        if abs(t - int(data["camera1_stamps"][0])) > PAIR_NS:
            raise ValueError("RGB pair skew")
        joints = at_exposure(data["names"], data["before"], data["after"], t)
        other = wrist_pose(model, joints, hand)
    try:
        a, b = correspondences(im, side)
    except ValueError as exc:
        if not str(exc).startswith("Insufficient common RGB texture"):
            raise
        pixels, measured = survey_scale_points(mount, im, k, ks, base, hand)
        print("垂姿無共視，已重認固定胸鏡標定點", len(pixels), "抬升後仍需雙鏡複核。")
    else:
        stereo = triangulate(a, b, k, ks, base, other, image_hw=im.shape[:2])
        pixels = a[stereo["keep"]]
        measured = stereo["depth_m"][stereo["keep"], 0]
    if len(pixels) < 32:
        raise ValueError("Insufficient triangulated RGB support")
    x, y = np.rint(pixels).astype(int).T
    _, relative, _ = initial(folder)
    sampled = relative[y.clip(0, len(im) - 1), x.clip(0, im.shape[1] - 1)]
    scale = scale_check(sampled, measured, pixels)
    return (im, relative * scale, k), base, hand, ks, side.shape[:2]


def correspondences(im, side):
    a, da = features(im)
    b, db = features(side)
    matcher = cv2.BFMatcher()
    reverse = {
        m.queryIdx: m.trainIdx
        for m, n in matcher.knnMatch(db, da, k=2)
        if m.distance < 0.72 * n.distance
    }
    pairs = [
        (m.queryIdx, m.trainIdx)
        for m, n in matcher.knnMatch(da, db, k=2)
        if m.distance < 0.72 * n.distance and reverse.get(m.trainIdx) == m.queryIdx
    ]
    if len(pairs) < 32:
        raise ValueError(f"Insufficient common RGB texture ({len(pairs)}/32)")
    i, j = np.array(pairs).T
    return a[i], b[j]


def scale_check(sampled, measured, pixels):
    ok = (sampled > 0) & np.isfinite(measured) & (measured > 0.16) & (measured < 1.2)
    if ok.sum() < 32 or np.ptp(pixels[ok], axis=0).min() < 65:
        raise ValueError("RGB registration has insufficient spatial support")
    a, b = sampled[ok], measured[ok]
    scale = float(np.median(b[::2] / a[::2]))
    if (
        not np.isfinite(scale)
        or scale <= 0
        or np.quantile(abs(b[1::2] - a[1::2] * scale), 0.9) > 0.012
    ):
        raise ValueError("RGB scale failed independent reprojection check")
    return scale


def survey_scale_points(mount, image, k, ks, base, hand):
    """Reobserve verified static landmarks with the fixed chest before wrist lift."""
    from scipy.spatial import cKDTree
    from rgb_mount import record
    from scene import stationary_print
    from sim3d.stereo import triangulate

    meta = json.loads(Path(mount).read_text())
    if (meta.get("method") != "rgb_fk_multiview_pnp" or meta.get("held_out") != 2
            or len(meta.get("captures", [])) < 6):
        raise ValueError("No validated multi-view RGB landmarks")
    folder = Path(meta["captures"][0])
    row = record(folder)
    if (row["digest"] != meta["robot_sha256"] or row["hw"] != image.shape[:2]
            or not np.allclose(k, row["k"]) or not np.allclose(ks, row["ks"])
            or meta.get("anchor_sha256") != station.digest(folder / "data.npz")):
        raise ValueError("Survey camera, reference or robot changed")
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        reference, _ = color(data, "camera1")
    a, b = correspondences(reference, image)
    stationary = np.linalg.norm(a - b, axis=1) <= 1.5
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        poly, _ = stationary_print(reference, data)
    outside = np.array([cv2.pointPolygonTest(poly, tuple(x), True) < -8 for x in a])
    stable = a[outside & stationary]
    if (len(stable) < max(60, 0.75 * outside.sum())
            or np.any(np.ptp(stable, axis=0) < np.array(image.shape[1::-1]) * 0.45)):
        raise ValueError("Survey background no longer fixed")
    tri = triangulate(row["a"], row["b"], k, ks, base, row["h"] @ hand, image_hw=row["hw"])
    distance, index = cKDTree(a[stationary]).query(row["a"][tri["keep"]])
    selected = distance < 0.75
    pixels = b[stationary][index[selected]]
    if len(np.unique(np.rint(pixels), axis=0)) < 32:
        raise ValueError("Too few reobserved survey landmarks")
    return pixels, tri["depth_m"][tri["keep"], 0][selected]
