"""Prepare the selected camera observations for an attended single-bag run."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "single"), str(HERE)]
import station
from geometry import at_exposure
from rgb_start import registered
from scene import stationary_print, rgb_guard, shelf, support_map

from active.pouch import print_scale
from route import ENCODER_TICK, JOINTS, active_rest_target, joint_limits, small_elbow_offset

SRDF = "dba73d593eb3e8fd0f2a6eb3ffac360000e61fa38a8b6edb63fffef9e6755816"


def semantic(folder):
    model = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--entrypoint",
            "cat",
            "laiting-isaac-verified-control:humble",
            "/opt/laiting/moveit/openarm_bimanual.srdf",
        ],
        timeout=15,
    )
    if hashlib.sha256(model).hexdigest() != SRDF:
        raise RuntimeError("unexpected V10 semantic description")
    (folder / "robot.srdf").write_bytes(model)


def supported_observation(data, stamp, xml, *, shelf_auto=False):
    """Keep raw exposure geometry separate from the non-executable MoveIt preview."""
    names, before, after = data["names"], data["before"], data["after"]
    measured = at_exposure(names, before, after, stamp)
    axes = JOINTS[:-1]
    limits = joint_limits(xml)[:-1]
    first, last = (dict(zip(names, sample[:, 1])) for sample in (before, after))
    a, b = ([float(row[n]) for n in axes] for row in (first, last))
    try:
        # Check both ends even if the interpolated exposure is inside bounds.
        first_target = active_rest_target(a, limits, previous=b)
        last_target = active_rest_target(b, limits, previous=a)
        projected = active_rest_target([measured[n] for n in axes], limits)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    # Require both raw samples to agree before previewing an inward move.
    if shelf_auto:
        elbow = "openarm_right_joint4"
        lo = limits[axes.index(elbow)][0]
        pair = first[elbow], last[elbow]
        if min(pair) < lo and not all(small_elbow_offset(q, lo) for q in pair):
            raise SupportRecheck(
                f"驅動未啟動。右肘 J4 兩筆實測 {first[elbow]:.6f} / {last[elbow]:.6f} rad，"
                "兩筆未同時落在可自動微彎的範圍內。"
                "確認雙臂紅燈停用且獨立支撐完全承重後，檢查支架和線材，"
                "讓右肘自然微彎，勿強推。無法安全調整請輸入 RED。"
            )
    changed = [
        n
        for i, n in enumerate(axes)
        if first_target[i] != a[i] or last_target[i] != b[i]
    ]
    if not changed:
        return {"joints": measured}
    preview = {**measured, **dict(zip(axes, projected))}
    return {
        "joints": preview,
        "measured_joints": measured,
        "support_recovery": {
            "motion_authority": False,
            "joints": {
                n: {
                    "before_rad": first[n],
                    "after_rad": last[n],
                    "exposure_rad": measured[n],
                    "preview_rad": preview[n],
                }
                for n in changed
            },
        },
    }


def observation(folder, *, observer=False, shelf_stop=False, shelf_auto=False, grasp=False):
    source = folder / "data.npz"
    with np.load(source, allow_pickle=False) as data:
        stamp = int(data["camera1_stamps"][0])
        start = supported_observation(
            data, stamp, (folder / "native.urdf").read_text(), shelf_auto=shelf_auto
        )
        if 'existing_driver' in data:
            start['existing_driver'] = json.loads(str(data['existing_driver']))
        if rgb_guard(data, "camera1")["hold"]:
            raise ValueError("chest changed or stalled during initialization")
        (folder / "initial.jpg").write_bytes(data["camera1_jpeg"].tobytes())
        if grasp:
            from active.shelf_stop import grasp_fixture

            return dict(active=True, grasp_test=True, **start, stamp_ns=stamp,
                        capture_sha256=station.digest(source), **grasp_fixture(folder, data))
        if observer:
            from active.observer_trial import fixture

            if start.get("support_recovery"):
                raise ValueError("空手觀察禁止自動修正雙臂超限起姿")
            reference = (
                station.ROOT / "research/three_bag_imitation/cod_snack_reference.jpg"
            )
            shutil.copyfile(reference, folder / "reference.jpg")
            return dict(
                active=True,
                rgb_only=True,
                **start,
                stamp_ns=stamp,
                capture_sha256=station.digest(source),
                **fixture(folder, data),
            )
    if shelf_stop:
        from active.shelf_stop import measure_shelf
        with np.load(source, allow_pickle=False) as data:
            chest, base, mode = measure_shelf(folder, data, auto=shelf_auto)
    else:
        chest, base, hand, ks, side_size = registered(folder)
        mode = dict(rgb_only=True, wrist_rgb={
            "hand_from_wrist": hand.tolist(), "K": ks.tolist(), "size": list(side_size),
        })
    reference = station.ROOT / "research/three_bag_imitation/cod_snack_reference.jpg"
    shutil.copyfile(reference, folder / "reference.jpg")
    with np.load(source, allow_pickle=False) as data:
        poly, hits = stationary_print(chest[0], data, reference)
    scene = shelf(chest, base, poly)
    camera = {"K": chest[2].tolist(), "size": list(chest[1].shape),
              "base_from_chest": base.tolist()}
    slots, cells = support_map(chest, base, scene)
    if not slots:
        raise ValueError("no observed support in front of the reference pouch")
    return {
        "active": True,
        **start,
        "scene": scene,
        "obstacles": scene["obstacles"],
        "slots": slots,
        "deck_cells": cells,
        "stamp_ns": stamp,
        "print_inliers": hits,
        **mode,
        "capture_sha256": station.digest(source),
        "chest": {
            "print_scale_m": print_scale(chest, poly, reference),
            **camera,
        },
    }


class SupportRecheck(ValueError):
    """The current capture stays blocked until a new supported measurement."""


def check_plan(result, *, grasp=False):
    view = result["left_view"]
    hint = view.get("support_hint")
    if (
        hint
        and view.get("strategy") == "HOLD"
        and "path" not in view
        and hint.get("motion_authority") is False
        and view.get("hold")
        in (
            ["start collision openarm_body_link0/wrist_camera"],
            ["start collision wrist_camera/openarm_body_link0"],
        )
    ):
        distance = float(hint["outward_mm"])
        if 15 <= distance <= 50:
            depth = view.get("start_contact_mm")
            overlap = f"約 {depth:.1f} mm" if depth is not None else ""
            raise SupportRecheck(
                f"驅動尚未啟動。左腕鏡預留空間與機身模型重疊{overlap}，並非實測接觸距離。\n"
                "僅在確認兩臂紅燈停用、有獨立支撐承重且無實際卡碰時，依現場手動示教方式，"
                f"保持垂姿，讓左腕支撐位置朝機器人自己的左側（遠離機身）外移約 {distance / 10:.1f} 公分。"
                "確認支架、線材與架緣淨空。有卡碰或無法安全調整請輸入 RED。"
            )
    sections = ("left_view", "assisted_pickup")
    if not grasp:
        sections += ("right_transfer",)
    for section in sections:
        if "hold" in result[section]:
            reasons = result[section]["hold"]
            examples = sorted(reasons, key=lambda reason: "descent" not in reason)
            raise ValueError(
                f"{section} 規劃未通過，詳見 plan.json。{' / '.join(examples[:3])}"
            )
    if grasp:
        if not view.get("path") or view.get("hand_lift_m", 0) < .08:
            raise ValueError("No checked observation lift")
        return
    transfer = result["right_transfer"]
    descent = transfer.get("final_descent", {})
    if "hold" in descent or not descent.get("waypoints"):
        reason = " / ".join(descent.get("hold", ["missing waypoints"]))
        raise ValueError(f"袋底下降路徑未通過。{reason}")
    returns = transfer.get("return_paths", {})
    if not transfer.get("withdraw") or not all(
        returns.get(side) for side in ("right", "left")
    ):
        raise ValueError("缺少已驗證的退爪或雙臂回程")


def retry_stationary(folder, reason, message):
    if (folder.parent / "blocked-start-auto").exists():
        raise SupportRecheck(message)
    (folder / "retry-stationary").touch(exist_ok=False)
    print(f"驅動未啟動。{reason}，將自動重測一次。請保持淨空，勿碰手臂。", flush=True)
    sys.exit(os.EX_TEMPFAIL)


def check_repeated_stall(folder, req):
    """An archived stall can request a fresh scan, never authorize motion."""
    from active.review import summarize

    if req.get('existing_driver'):
        # A new operator-owned driver gets one measured, checked recovery;
        # an archived driver cannot lock it out before any live observation.
        return
    elbow = req.get("support_recovery", {}).get("joints", {}).get("openarm_right_joint4")
    if not elbow or req.get("shelf_auto") is not True:
        return
    run = folder.parent
    previous = max((p.parent for p in run.parent.glob("????????-??????-*/native_started.json")
                    if p.parent.name < run.name), default=None)
    if previous is None:
        return
    stall = summarize(previous)["stalled_elbow"]
    if stall and all(abs(elbow[k] - stall["measured_rad"]) <= ENCODER_TICK + 1e-12
                     for k in ("before_rad", "after_rad")):
        if (run / "blocked-start-auto").exists():
            (folder / "elbow-hold").touch(exist_ok=False)
        retry_stationary(
            folder, f"右肘 J4 接近上次校正未動的位置（{stall['measured_rad']:.6f} rad）",
            f"驅動未啟動。右肘 J4 上次目標 {stall['reference_rad']:+.6f} rad，"
            f"{stall['samples']} 筆實測均為 {stall['measured_rad']:.6f} rad。"
            f"本次 {elbow['before_rad']:.6f} / {elbow['after_rad']:.6f} rad，"
            "仍在原位附近，不重送同一校正。重測只讀取角度，不會微彎。",
        )


def main():
    os.umask(0o077)
    folder = Path(sys.argv[1])
    folder.mkdir(mode=0o700)
    semantic(folder)
    if sys.argv[2:] == ["--mock"]:
        return
    grasp = sys.argv[2:] == ["--grasp-test"]
    shelf_auto = grasp or sys.argv[2:] == ["--shelf-auto"]
    shelf_stop = shelf_auto or sys.argv[2:] == ["--shelf-stop"]
    survey = sys.argv[2:] == ["--survey-rgb"]
    observer = survey or sys.argv[2:] == ["--observer"]
    if (
        (sys.argv[2:] and not (observer or shelf_stop))
        or not sys.stdin.isatty()
        or os.environ.get("OPENARM_ROUTE") != "active"
    ):
        raise ValueError("run active from an attended terminal")
    cv2.setNumThreads(1)
    os.environ.update(LC_ALL="C.UTF-8", LANG="C.UTF-8")
    station.acquire(folder, True, 2.0, chest_only=True, supported_start=True, shelf_depth=shelf_stop)
    req = observation(folder, observer=observer, shelf_stop=shelf_stop, shelf_auto=shelf_auto, grasp=grasp)
    if shelf_auto:
        req["shelf_auto"] = True
        check_repeated_stall(folder, req)
    if survey:
        req["survey_rgb"] = True
    for name, record in req.get("support_recovery", {}).get("joints", {}).items():
        if shelf_auto and name == "openarm_right_joint4":
            authorized = "直接啟動授權" if os.getenv('OPENARM_DIRECT_START') == '1' else "GREEN"
            print(f"右肘輕微低於下限。{authorized}後驗路通過才自動微彎一次，未入界不抬臂。", flush=True)
        print(
            f"{name} 兩筆實測 {record['before_rad']:.6f} / {record['after_rad']:.6f} rad，"
            f"預檢採 {record['preview_rad']:.6f} rad。啟動後須確認實測已回到範圍內並重算全程。",
            flush=True,
        )
    result = station.plan(folder, req)
    result["capture_sha256"] = req["capture_sha256"]
    (folder / "plan.json").write_text(json.dumps(result, allow_nan=False))
    if observer:
        view = result["left_view"]
        if (
            result.get("stages") != ["left_view", "observe_again"]
            or "hold" in view
            or not view.get("path")
            or view.get("hand_lift_m", 0) < 0.08
            or not 0 < time.time_ns() - req["stamp_ns"] < 100e9
        ):
            raise ValueError(
                f"左臂規劃未通過 {view.get('hold', 'invalid or stale path')}"
            )
        print(
            "空手抬臂預檢通過，固定場景匹配",
            req["fixed_reference_matches"],
            "MoveIt 檢查",
            result["state_checks"],
        )
        return
    try:
        check_plan(result, grasp=grasp)
    except SupportRecheck as exc:
        if req.get('existing_driver'):
            raise ValueError('手動控制器保持原狀；本輪起姿碰撞檢查未通過。請先完成支撐交接及停用，再調整起姿。') from exc
        retry_stationary(folder, "左腕起姿需複核", str(exc))
    if not 0 < time.time_ns() - req["stamp_ns"] < 100e9:
        raise ValueError("station capture expired")
    if grasp:
        from active.shelf_stop import verify

        verify(req, result, auto=True, grasp=True)
        print("左臂觀察與第一包夾取、抬袋預檢通過。", result["state_checks"], "MoveIt checks", flush=True)
        return
    transfer = result["right_transfer"]
    if shelf_stop:
        from active.shelf_stop import check_reference
        check_reference(transfer)
        print("第一包示教搬運點保留", transfer["carry_reference"]["kept"], "/ 22")
    if "placement_adjustment" in transfer:
        before = transfer["placement_adjustment"]["initial"]
        after = transfer["final_descent"]
        print(
            f"原槽位已調整擺放角度，模型誤差從 {before['mm']:.2f} mm / {before['deg']:.2f}° "
            f"降到 {after['tip_error_mm']:.3f} mm / {after['tip_error_deg']:.3f}°",
            flush=True,
        )
    print(
        "t0",
        result["left_view"]["strategy"],
        "checked states",
        result["state_checks"],
        "candidate",
        result["right_transfer"]["slot_m"],
        "yaw (rad)",
        result["right_transfer"]["yaw_rad"],
        "descent gap (mm)",
        result["right_transfer"]["final_descent"]["modeled_gap_mm"],
        "withdrawal and both returns checked",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except SupportRecheck as exc:
        print(exc, file=sys.stderr, flush=True)
        sys.exit(os.EX_TEMPFAIL)
    except ValueError as exc:
        sys.exit(f"本輪在驅動啟動前停止。{exc}")
