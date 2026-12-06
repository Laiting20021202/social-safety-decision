"""Stationary capture, independent camera fit, and private MoveIt preview."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile

import cv2
import numpy as np

import station
from capture import CAMERAS
from geometry import at_exposure, decode, mount_from_views, rigid, stereo, wrist_pose
from kinematics import Model, tip_error
from route import ARM, FINGER
from scene import check_reference, printed_face, rgb_guard, shelf, support_map


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def hand(data, folder):
    stamp = float(data["baseline_ns"]) if "baseline_ns" in data else data["fixed_left_stamps"][0]
    q = at_exposure(data["names"], data["before"], data["after"], stamp)
    model = Model((folder / "native.urdf").read_text())
    return q, wrist_pose(model, q, np.eye(4))


def lift_check(start, raised):
    a, b = start
    q, h = raised
    lift = float(h[2, 3] - b[2, 3])
    if not np.isfinite(lift) or lift < 0.08:
        raise ValueError("left hand has not risen 80 mm from the observed start")
    if max(abs(a[n] - q[n]) for n in ARM["right"]) > 0.015 or abs(a[FINGER] - q[FINGER]) > 0.001:
        raise ValueError("right arm or gripper moved during observation")
    return dict(hand_lift_m=lift, right_unchanged=True)


def survey_start(folder):
    if not sys.stdin.isatty():
        raise ValueError("survey requires an attended terminal")
    print("左腕取景量測。只查編碼器與取像，沒有馬達使能、抬臂或抓取命令。")
    print("僅在兩臂已獨立支撐、驅動停用、工作區淨空、急停可及，且本次准許讀取編碼器時執行。")
    if input("符合條件請輸入 CHECK，其他輸入結束。 ").strip() != "CHECK":
        raise ValueError("cancelled before baseline")
    before = folder / "baseline"
    before.mkdir()
    station.acquire(before, True, 2.0, baseline=True)
    with np.load(before / "data.npz", allow_pickle=False) as data:
        hand(data, before)
    print("起姿已記錄。此工具不會抬臂。只可用現場已驗證的停用驅動示教與支撐程序取得左腕抬起視角。")
    print("右臂保持原位。若無可靠支撐、出現阻力或線材拉緊，請結束本次測試。")
    if input("左腕看見遠端包與架面、已停穩並妥善支撐、人員離開後，輸入 VIEW。 ").strip() != "VIEW":
        raise ValueError("cancelled before raised observation")


def fit(folders):
    records = []
    ids = set()
    for folder in folders:
        with np.load(folder / "data.npz", allow_pickle=False) as data:
            if "names" not in data or any(rgb_guard(data, c)["hold"] for c in CAMERAS):
                raise ValueError("fit needs stationary captures and encoder readings")
            h = hand(data, folder)[1]
            if any(
                np.linalg.norm(h[:3, 3] - prior[:3, 3]) < 0.012
                and np.linalg.norm(h[:3, :3] - prior[:3, :3]) < 0.09
                for prior, _ in records
            ):
                raise ValueError("repeated observation pose")
            ids.add(station.digest(folder / "native.urdf"))
            t, _ = stereo(decode(data, "fixed_left"), decode(data, "camera1"))
            records.append((h, t))
    if len(ids) != 1:
        raise ValueError("inconsistent robot descriptions")
    return dict(
        **mount_from_views(records), robot_sha256=ids.pop(), cameras=CAMERAS, motion_authority=False
    )


def annotate(folder, chest, wrist, poly, base, scene, slots):
    image = chest[0].copy()
    cv2.polylines(image, [np.rint(poly).astype("i4")], True, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.putText(
        image, "OCCUPIED", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 140, 255), 2, cv2.LINE_AA
    )
    for x, y, _ in slots:
        point = np.linalg.solve(base, [x, y, scene["deck_z_m"], 1.0])
        u, v, z = chest[2] @ point[:3]
        if z > 0:
            cv2.circle(image, (round(u / z), round(v / z)), 5, (60, 230, 85), 2, cv2.LINE_AA)
    other = wrist[0].copy()
    cv2.putText(
        other,
        "LEFT WRIST / PREVIEW ONLY",
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (60, 75, 165),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(folder / "preview.jpg"), np.hstack([image, other])):
        raise OSError("preview write failed")


def lift_only(folder, opts, report):
    """Plan the first observation from chest geometry and joint feedback alone."""
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        chest = decode(data, "camera1", paired=False)
        if "names" not in data:
            raise ValueError("lift preview requires observed encoders")
        q = at_exposure(data["names"], data["before"], data["after"], int(data["camera1_stamps"][0]))
        guard = rgb_guard(data, "camera1")
    report.update(
        lift_only=True, stationary_hold=guard["hold"], rgb={"camera1": guard}, wrist_used=False
    )
    if guard["hold"]:
        raise ValueError("changed or stale chest observation")
    base = rigid(
        json.loads((station.ROOT / "hardware/hand_guided/chest-survey.json").read_text())[
            "base_from_camera"
        ]
    )
    poly, hits = printed_face(chest[0])
    scene = shelf(chest, base, poly)
    report.update(print_inliers=hits, scene=scene)
    req = dict(
        lift_only=True,
        joints=q,
        scene=scene,
        obstacles=scene["obstacles"],
        chest=dict(K=chest[2].tolist(), size=list(chest[1].shape), base_from_chest=base.tolist()),
    )
    result = station.plan(folder, req)
    result["capture_sha256"] = station.digest(folder / "data.npz")
    write(folder / "plan.json", result)
    view = result["left_view"]
    report.update(
        stages=result["stages"],
        state_checks=result["state_checks"],
        left_strategy=view["strategy"],
        hand_lift_m=view.get("hand_lift_m"),
        left_coverage=view.get("coverage"),
        observation_after_lift_required=result["observation_after_lift_required"],
    )
    report["hold"] += view.get("hold", [])
    if "path" in view:
        report["hold"].append("preview only, observe raised wrist before alignment or pickup")
    if not opts.no_gpu:
        report["gpu"] = station.gpu(folder)
    return 0 if "path" in view and "hold" not in view else 2


def analyze(folder, opts, report):
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        chest, wrist = decode(data, "camera1"), decode(data, "fixed_left")
        report["skew_ms"] = round(
            abs(int(data["camera1_stamps"][0]) - int(data["fixed_left_stamps"][0])) * 1e-6, 3
        )
        report["rgb"] = {c: rgb_guard(data, c) for c in CAMERAS}
        report["stationary_hold"] = any(r["hold"] for r in report["rgb"].values())
        if report["stationary_hold"]:
            report["hold"].append("stationary view changed or stale, acquire a new scene")
        if "names" in data:
            q, bh = hand(data, folder)
            report["base_from_left_hand"] = bh.tolist()
            report["encoder_span_ms"] = round(
                (data["after"][:, 0].max() - data["before"][:, 0].min()) * 1e-6, 2
            )
        else:
            q = None
        try:
            cw, quality = stereo(wrist, chest)
            report["stereo"] = dict(chest_from_wrist=cw.tolist(), quality=quality)
        except ValueError as exc:
            report["stereo"] = dict(unavailable=str(exc))
        base = rigid(
            json.loads((station.ROOT / "hardware/hand_guided/chest-survey.json").read_text())[
                "base_from_camera"
            ]
        )
        report["extrinsics"] = "historical chest survey, unverified wrist"
        req = {}
        if opts.mount:
            mount = json.loads(opts.mount.read_text())
            if mount["cameras"] != CAMERAS or mount["robot_sha256"] != station.digest(
                folder / "native.urdf"
            ):
                raise ValueError("mount file does not match cameras and robot")
            base = rigid(mount["base_from_chest"])
            hw = rigid(mount["hand_from_wrist"])
            req["hand_from_wrist"] = hw.tolist()
            report["extrinsics"] = "multi-view fit, independent metrology pending"
            if q:
                report["base_from_wrist"] = (bh @ hw).tolist()
        elif opts.plan or opts.challenge:
            report["hold"].append("wrist direction remains an estimate without a measured mount")
        poly, hits = printed_face(chest[0])
        scene = shelf(chest, base, poly)
        slots, cells = support_map(chest, base, scene)
        report.update(print_inliers=hits, scene=scene, candidate_slots_m=slots)
        annotate(folder, chest, wrist, poly, base, scene, slots)
        if not slots:
            report["hold"].append("no supported slot in front of occupied reference")
        if (folder / "baseline").is_dir():
            prior = folder / "baseline"
            if station.digest(folder / "native.urdf") != station.digest(prior / "native.urdf"):
                raise ValueError("robot model changed during survey")
            with np.load(prior / "data.npz", allow_pickle=False) as baseline:
                if (
                    not 0
                    < int(data["fixed_left_stamps"][0]) - int(baseline["baseline_ns"])
                    < 900 * 10**9
                ):
                    raise ValueError("stale or reversed survey observations")
                raised = lift_check(hand(baseline, prior), (q, bh))
            report["observed_lift"] = raised
            if "quality" not in report["stereo"]:
                raise ValueError("raised wrist lacks verified common RGB-D features")
            wrist_poly, wrist_hits = printed_face(wrist[0])
            report["wrist_print_inliers"] = wrist_hits
            report["common_reference"] = check_reference(chest, wrist, poly, wrist_poly, cw)
            if opts.mount:
                delta, angle = tip_error(base @ cw, bh @ hw)
                if delta > 0.025 or angle > np.deg2rad(3.0):
                    raise ValueError("observed stereo pose disagrees with calibrated FK")
            # Use only the independently matched print on the newly observed raised wrist.
            # Each bearing is expressed in that wrist camera's optical coordinates.
            centre = np.mean(wrist_poly, axis=0)
            ray = np.linalg.solve(wrist[2], np.r_[centre, 1.0])
            if not np.isfinite(ray).all() or ray[2] <= 0:
                raise ValueError("invalid raised wrist print bearing")
            req["raised_target_ray"] = ray.tolist()
            req["measured_raised_view"] = raised
        req.update(
            chest=dict(K=chest[2].tolist(), size=list(chest[1].shape), base_from_chest=base.tolist()),
            joints=q,
            scene=scene,
            deck_cells=cells,
            obstacles=scene["obstacles"],
            slots=slots,
            challenge=opts.challenge,
        )
    if opts.plan or opts.challenge:
        if q is None:
            raise ValueError("planning needs observed encoder samples")
        if not report["stationary_hold"] and slots:
            result = station.plan(folder, req)
            result["capture_sha256"] = station.digest(folder / "data.npz")
            write(folder / "plan.json", result)
            for key in ("left_view", "assisted_pickup", "right_transfer"):
                report["hold"] += result[key].get("hold", [])
            report["pickup_stages_checked"] = result["assisted_pickup"]["checked"]
            report["entry_from_rest_checked"] = result["assisted_pickup"].get(
                "entry_from_rest_checked", False
            )
            report["state_checks"] = result["state_checks"]
            report["stages"] = result["stages"]
            report["observation_after_lift_required"] = result["observation_after_lift_required"]
            report["left_coverage"] = result["left_view"].get("coverage")
            report["left_strategy"] = result["left_view"].get("strategy")
            report["wrist_alignment"] = result["left_view"].get("alignment")
            report["hand_lift_m"] = result["left_view"].get("hand_lift_m")
            if result["observation_after_lift_required"]:
                report["hold"].append("simulated lift only, awaiting fresh raised wrist observation")
            r = result["right_transfer"]
            report["transfer"] = {
                k: v
                for k, v in r.items()
                if k not in ("carry", "approach", "target_bag_pose", "challenge", "final_descent")
            }
            descent = r.get("final_descent", {})
            report["hold"] += descent.get("hold", [])
            report["modeled_final_gap_mm"] = descent.get("modeled_gap_mm")
            if "challenge" in r:
                report["virtual_obstacle"] = {k: v for k, v in r["challenge"].items() if k != "carry"}
                if r["challenge"]["status"] == "HOLD":
                    report["hold"].append("virtual challenge blocked, no replacement path")
    if not opts.no_gpu:
        report["gpu"] = station.gpu(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("scan", "survey", "replay", "fit"):
        op = modes.add_parser(mode)
        op.add_argument("--out", type=Path, help="new private directory")
        if mode == "fit":
            op.add_argument("folders", nargs="+", type=Path)
            continue
        if mode in ("scan", "survey"):
            op.add_argument(
                "--encoders", action="store_true", help="authorized disabled-drive CAN refresh only"
            )
            op.add_argument("--seconds", type=float, default=2.0)
        else:
            op.add_argument("source", type=Path)
        if mode in ("scan", "replay"):
            op.add_argument(
                "--lift-only", action="store_true", help="chest-only left lift forecast, no actuation"
            )
        op.add_argument("--mount", type=Path)
        op.add_argument("--plan", action="store_true")
        op.add_argument(
            "--challenge", action="store_true", help="also test a virtual obstruction offline"
        )
        op.add_argument("--no-gpu", action="store_true")
    opts = parser.parse_args()
    limited = getattr(opts, "lift_only", False)
    if limited:
        if opts.challenge or opts.mount:
            parser.error("--lift-only does not use a wrist mount or right transfer challenge")
        opts.plan = True
    if opts.mode in ("scan", "survey"):
        if opts.mode == "survey":
            opts.plan = True
        if not 0.5 <= opts.seconds <= 10:
            parser.error("stationary RGB interval must be 0.5 to 10 s")
        if (opts.plan or opts.challenge) and not opts.encoders:
            parser.error("live planning requires --encoders with site authorization")
    os.umask(0o077)
    if opts.out:
        folder = opts.out.resolve()
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        root = Path.home() / ".local/state/openarm-readiness"
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="single-", dir=root))
    print("Evidence", folder, flush=True)
    report = dict(
        mode=opts.mode,
        motion_authority=False,
        release=False,
        hold=[
            "chest-to-base and fixture placement lack independent verification",
            "grip, braking and intervention response not tested on hardware",
        ],
    )
    status = 0
    try:
        if opts.mode == "fit":
            write(folder / "mount.json", fit(opts.folders))
        else:
            if opts.mode in ("scan", "survey"):
                if opts.mode == "survey":
                    survey_start(folder)
                station.acquire(folder, opts.encoders, opts.seconds, chest_only=limited)
            else:
                for name in ("data.npz", "native.urdf"):
                    shutil.copyfile(opts.source / name, folder / name)
                if (opts.source / "baseline").is_dir():
                    (folder / "baseline").mkdir()
                    for name in ("data.npz", "native.urdf"):
                        shutil.copyfile(opts.source / "baseline" / name, folder / "baseline" / name)
            if limited:
                status = lift_only(folder, opts, report)
            else:
                analyze(folder, opts, report)
                if (
                    report["stationary_hold"]
                    or not report["candidate_slots_m"]
                    or (opts.plan or opts.challenge)
                    and report.get("modeled_final_gap_mm") is None
                ):
                    status = 2
    except (
        EOFError,
        KeyboardInterrupt,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        cv2.error,
        subprocess.SubprocessError,
    ) as e:
        report["error"] = str(e) or type(e).__name__
        status = 2
    write(folder / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))
    if opts.mode == "survey":
        print("取景檢查停止，請查看 report.json。" if status else "取景與右臂離線規劃已完成。")
        print("雙臂未收到動作命令。請依現場支撐程序結束量測。")
    return status
