"""Tag-free dual D415 mount survey from stationary, encoder-bracketed RGB poses."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import station
from capture import CAMERAS, PAIR_NS
from geometry import at_exposure, rigid, same_wrist_pose, wrist_pose
from mount_search import novel, seek
from rgb_start import color, correspondences
from scene import rgb_guard
from scipy.spatial.transform import Rotation

from kinematics import Model
from sim3d.stereo import StereoError, triangulate


def pair_pose(chest, side, k, ks):
    """Recover chest-from-wrist rotation and translation direction, never scale."""
    a, b = correspondences(chest, side)
    x, y = [
        cv2.undistortPoints(p[:, None, :], K, None).reshape(-1, 2)
        for p, K in ((a, k), (b, ks))
    ]
    focal = min(k[0, 0], k[1, 1], ks[0, 0], ks[1, 1])
    e, mask = cv2.findEssentialMat(
        y, x, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1 / focal
    )
    if e is None or e.shape != (3, 3) or mask is None:
        raise ValueError("No unique calibrated RGB geometry")
    _, rotation, t, support = cv2.recoverPose(e, y, x, np.eye(3), mask=mask)
    good = support.ravel() != 0
    a, b = a[good], b[good]
    if len(a) < 32 or any(np.ptp(p, axis=0).min() < 65 for p in (a, b)):
        raise ValueError("Insufficient distributed positive-range matches")
    _, planar = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if planar is None or planar.mean() > 0.9:
        raise ValueError("Only a planar match, no reliable parallax")
    return rotation, t.ravel(), a, b


def record(folder):
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        im, k = color(data, "camera1")
        side, ks = color(data, "fixed_left")
        if im.shape != side.shape:
            raise ValueError("Mismatched image sizes")
        stamps = [int(data[name + "_stamps"][0]) for name in CAMERAS]
        if abs(stamps[0] - stamps[1]) > PAIR_NS:
            raise ValueError("Camera skew")
        if any(rgb_guard(data, name)["hold"] for name in CAMERAS):
            raise ValueError("Images moved during capture")
        for stamp in stamps:
            q = at_exposure(data["names"], data["before"], data["after"], stamp)
    xml = folder / "native.urdf"
    h = wrist_pose(Model(xml.read_text()), q, np.eye(4))
    r, d, a, b = pair_pose(im, side, k, ks)
    return {
        "h": h,
        "r": r,
        "d": d,
        "a": a,
        "b": b,
        "k": k,
        "ks": ks,
        "hw": im.shape[:2],
        "digest": station.digest(xml),
        "stamp": stamps[1],
        "folder": folder,
    }


def rotation_basis(hands, cameras):
    """Choose a common reference within the training set, never the holdouts."""
    choices = []
    for i in range(len(hands)):
        axes = [Rotation.from_matrix(m @ m[i].T).as_rotvec() for m in (hands, cameras)]
        scores = [np.linalg.svd(a, compute_uv=False)[1] for a in axes]
        choices.append((min(scores), i, scores, axes))
    score, i, scores, axes = max(choices, key=lambda item: item[0])
    detail = f"reference={i + 1} FK={scores[0]:.4f} RGB={scores[1]:.4f}"
    if score < 0.18:
        raise ValueError(f"Need independent rotations about two axes ({detail}, min=0.18)")
    print("雙軸核對", detail, flush=True)
    return Rotation.align_vectors(*axes)[0].as_matrix()


def seed(rows):
    """Solve H_i X = Y [R_i, s_i d_i] with a separate unknown baseline per view."""
    if len(rows) < 6:
        raise ValueError(f"可用實機視角 {len(rows)}/6，尚未標定。")
    if len({row["digest"] for row in rows}) != 1:
        raise ValueError("Inconsistent URDF")
    for i, row in enumerate(rows):
        for other in rows[:i]:
            if row["stamp"] == other["stamp"] or same_wrist_pose(row["h"], other["h"]):
                raise ValueError("Repeated exposure or wrist pose")
    train = rows[:-2]
    hands = np.stack([v["h"][:3, :3] for v in train])
    cameras = np.stack([v["r"] for v in train])
    base, hand = np.eye(4), np.eye(4)
    base[:3, :3] = rotation_basis(hands, cameras)
    hand[:3, :3] = (
        Rotation.from_matrix(hands.transpose(0, 2, 1) @ base[:3, :3] @ cameras)
        .mean()
        .as_matrix()
    )
    a = np.zeros((3 * len(train), 6 + len(train)))
    for i, row in enumerate(train):
        block = a[i * 3 : i * 3 + 3]
        block[:, :3], block[:, 3:6] = hands[i], -np.eye(3)
        block[:, 6 + i] = -base[:3, :3] @ row["d"]
    b = -np.concatenate([row["h"][:3, 3] for row in train])
    solution, _, rank, sv = np.linalg.lstsq(a, b, rcond=None)
    if rank < a.shape[1] or sv[0] / sv[-1] > 150 or np.any(solution[6:] < 0.03):
        raise ValueError("Ill-conditioned baseline or camera scale")
    hand[:3, 3], base[:3, 3] = solution[:3], solution[3:6]
    from fk_bundle import fit

    base, hand, stats = fit(train, base, hand)
    return base, hand, stats


def estimate(rows):
    base, hand, stats = seed(rows)
    train = rows[:-2]
    hands = np.stack([v["h"][:3, :3] for v in train])
    cameras = np.stack([v["r"] for v in train])
    print("FK_RGB_FIT", json.dumps(stats, allow_nan=False), flush=True)
    if max(stats["p90_px"]) > 2:
        raise ValueError("固定腕鏡外參無法重現各姿勢的 RGB 特徵，P90 超過 2 px")
    # Translation cannot repair a failed rotation. Report it before triangulation.
    residuals = np.degrees(Rotation.from_matrix(
        hands @ hand[:3, :3] @ cameras.transpose(0, 2, 1) @ base[:3, :3].T
    ).magnitude())
    if not np.isfinite(residuals).all() or max(residuals) > 2:
        raise ValueError(f"FK/RGB 旋轉不一致，各訓練姿勢誤差 {residuals.round(2).tolist()} 度，上限 2 度")
    mm, deg, counts = [], [], []
    for row in rows:
        target = rigid(row["h"] @ hand)
        predicted = rigid(np.linalg.solve(base, target))
        xyz = predicted[:3, 3]
        length = float(xyz @ row["d"])
        if length < 0.03:
            raise ValueError("Inconsistent baseline direction")
        mm.append(float(1000 * np.linalg.norm(xyz - length * row["d"])))
        deg.append(
            float(
                np.degrees(
                    Rotation.from_matrix(predicted[:3, :3] @ row["r"].T).magnitude()
                )
            )
        )
        tri = triangulate(
            row["a"], row["b"], row["k"], row["ks"], base, target, image_hw=row["hw"]
        )
        keep = tri["keep"]
        if (
            keep.sum() < max(32, 0.75 * len(keep))
            or np.ptp(row["a"][keep], axis=0).min() < 65
        ):
            raise ValueError("Insufficient verified stereo reprojections")
        counts.append(int(keep.sum()))
    if not np.isfinite([mm, deg]).all() or max(mm) > 15 or max(deg) > 2:
        raise ValueError("Mount or held-out poses disagree")
    # The translation residual is perpendicular to the estimated ray. It
    # cannot substitute for the full metric errors required by calibrated().
    return {
        "cameras": CAMERAS,
        "robot_sha256": rows[0]["digest"],
        "base_from_chest": base.tolist(),
        "hand_from_wrist": hand.tolist(),
        "fk_bundle": stats,
        "ray_residual_mm": mm,
        "rotation_error_deg": deg,
        "stereo_inliers": counts,
        "held_out": 2,
        "motion_authority": False,
        "captures": [str(v["folder"]) for v in rows],
    }


def verify_metric(rows, result):
    """Re-localize each wrist against other training captures, never its own map."""
    from scipy.spatial import cKDTree

    base, hand = rigid(result["base_from_chest"]), rigid(result["hand_from_wrist"])
    references = []
    for row in rows[:-2]:
        tri = triangulate(
            row["a"],
            row["b"],
            row["k"],
            row["ks"],
            base,
            row["h"] @ hand,
            image_hw=row["hw"],
        )
        references.append((cKDTree(row["a"][tri["keep"]]), tri["xyz_base"]))
    errors, angles = [], []
    for i, row in enumerate(rows):
        if (
            row["hw"] != rows[0]["hw"]
            or not np.allclose(row["k"], rows[0]["k"])
            or not np.allclose(row["ks"], rows[0]["ks"])
        ):
            raise ValueError("Intrinsics or image resolution changed")
        matches = [[] for _ in row["a"]]
        for j, (tree, xyz) in enumerate(references):
            if i == j:
                continue
            distances, indices = tree.query(row["a"])
            for group, dist, index in zip(matches, distances, indices):
                if dist < 1.0:
                    group.append(xyz[index])
        points, pixels = [], []
        for group, uv in zip(matches, row["b"]):
            if len(group) < 2 or np.linalg.norm(np.ptp(group, axis=0)) > 0.010:
                continue
            center = np.median(group, axis=0)
            if any(np.linalg.norm(center - p) < 0.002 for p in points):
                continue
            points.append(center)
            pixels.append(uv)
        if len(points) < 16:
            raise ValueError(f"第 {i + 1} 組只有 {len(points)} 個跨視角穩定定位點")
        p, uv = np.array(points), np.array(pixels)
        ok, r, t, idx = cv2.solvePnPRansac(
            p,
            uv,
            row["ks"],
            None,
            iterationsCount=300,
            reprojectionError=2.0,
            confidence=0.999,
        )
        if not ok or idx is None or len(idx) < max(16, len(p) * 0.8):
            raise ValueError("Independent wrist localization failed")
        p, uv = p[idx.ravel()], uv[idx.ravel()]
        if (
            np.ptp(uv, axis=0).min() < 65
            or np.linalg.svd(p - p.mean(0), compute_uv=False)[2] / np.sqrt(len(p))
            < 0.01
        ):
            raise ValueError("Wrist localization landmarks lack depth or image spread")
        r, t = cv2.solvePnPRefineLM(p, uv, row["ks"], None, r, t)
        optical = np.eye(4)
        optical[:3, :3], optical[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
        if np.min(p @ optical[2, :3] + optical[2, 3]) <= 0:
            raise ValueError("Landmark behind the wrist")
        delta = rigid(optical @ row["h"] @ hand)
        errors.append(float(np.linalg.norm(delta[:3, 3]) * 1000))
        angles.append(
            float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        )
    if not np.isfinite([errors, angles]).all() or max(errors) > 15 or max(angles) > 2:
        raise ValueError("Metric cross-view check failed")
    return {
        **result,
        "errors_mm": errors,
        "errors_deg": angles,
        "independent_metrology": False,
        "method": "rgb_fk_multiview_pnp",
        "image_hw": list(rows[0]["hw"]),
    }


def live_check():
    """Verify overlap before any encoder query. A failed check cannot authorize motion."""
    from hand_observe import next_rgb, source

    with source() as feed:
        last = (0, 0)
        for i in range(3):
            _, views, last, *_ = next_rgb(feed, last)
            images = [cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 1) for v in views]
            try:
                _, _, a, _ = pair_pose(*images, views[0]["K"], views[1]["K"])
                print(f"雙鏡 RGB {i + 1}/3，共同內點 {len(a)}")
            except (ValueError, cv2.error) as exc:
                print(f"雙鏡尚無可用共同視野。{exc}。未查詢編碼器或使能。")
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="*")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--finish", type=Path, help="Validate a completed survey-lift capture set")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seek", type=int, metavar="SECONDS")
    args = parser.parse_args()
    if args.finish is not None:
        if args.live or args.collect or args.inspect or args.captures or args.seek is not None:
            parser.error("Use --finish alone")
        args.captures = sorted(args.finish.glob("pose-*"))
        if len(args.captures) < 6:
            raise ValueError(f"可用視角 {len(args.captures)}/6，未建立外參。保留已擷取的樣本。")
    if args.seek is not None:
        if args.live or args.inspect or args.captures or not 1 <= args.seek <= 600:
            parser.error("--seek 1..600 may only be combined with --collect")
        if not args.collect:
            return 0 if seek([], args.seek, pair_pose) else 2
    if args.live:
        if args.captures or args.collect or args.inspect:
            parser.error("Use --live alone")
        return 0 if live_check() else 2
    if args.collect and (args.captures or args.inspect):
        parser.error("Use --collect alone")
    if not args.collect and not args.captures:
        parser.error("Choose --collect or supply recorded capture directories")
    os.umask(0o077)
    root = Path.home() / ".local/state/openarm-readiness"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="d415-mount-", dir=root))
    print("實機 RGB 外參資料", out, flush=True)
    if args.collect and not sys.stdin.isatty():
        parser.error("An attended terminal is required")
    rows = []
    auto = args.seek is not None
    if auto:
        print("僅限停用示教與雙臂獨立支撐。手臂不會自行移動，無主動停臂。")
        print("每個新穩定角度自動讀取雙鏡及停用編碼器，最多 12 次，Ctrl+C 結束。")
        if input("輸入 SURVEY 授權本輪採集，其他輸入結束。 ").strip() != "SURVEY":
            return 2
    for i in range(12 if args.collect else len(args.captures)):
        if args.collect:
            if auto:
                if not seek([v["r"] for v in rows], args.seek, pair_pose):
                    return 2
            else:
                print(
                    "不啟動驅動。僅限實驗室停用示教，兩臂獨立支撐、急停可及、人員撤離。"
                )
                print(
                    "兩鏡須看見同一處有前後層次的靜止紋理。每次改變左腕位置和角度後停穩。"
                )
                if (
                    input(
                        "輸入 SAMPLE 授權本次讀取編碼器和 RGB，其他輸入結束。 "
                    ).strip()
                    != "SAMPLE"
                ):
                    return 2
                if not live_check():
                    continue
            folder = out / f"pose-{i:02d}"
            folder.mkdir()
            station.acquire(folder, True, 2.0, mount_rgb=True)
        else:
            folder = args.captures[i].resolve()
        try:
            row = record(folder)
            if auto and not novel(row["r"], [v["r"] for v in rows]):
                raise ValueError("採集時角度重複或旋轉軸不足")
            if any(same_wrist_pose(row["h"], v["h"]) for v in rows):
                raise ValueError("Repeated wrist pose")
        except (ValueError, cv2.error) as exc:
            print(folder, "無法用於標定", exc, flush=True)
            continue
        rows.append(row)
        print(folder.name, "有效視角", len(rows), "匹配點", len(row["a"]), flush=True)
        if args.collect and len(rows) >= 6:
            break
    if args.inspect:
        return 0 if len(rows) == len(args.captures) else 2
    candidate = estimate(rows)
    path = out / "mount-candidate.json"
    path.write_text(json.dumps(candidate, indent=2, allow_nan=False))
    print("初步外參候選，不能用於實機。", path)
    verified = verify_metric(rows, candidate)
    verified["anchor_sha256"] = station.digest(rows[0]["folder"] / "data.npz")
    mount = out / "mount.json"
    mount.write_text(json.dumps(verified, indent=2, allow_nan=False))
    if args.finish:
        pointer = root / "survey-mount.json"
        link = out / "verified-link"
        link.symlink_to(mount)
        link.replace(pointer)
        print("已通過跨視角與留出檢查。下次 active 會讀取", pointer)
    else:
        print("已經跨視角和留出檢查。檔案不會自動安裝或使能。", mount)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        EOFError,
        cv2.error,
        StereoError,
        subprocess.SubprocessError,
        np.linalg.LinAlgError,
    ) as exc:
        raise SystemExit(f"實機標定未完成。{exc}") from exc
