"""Summarize one archived active trial without importing ROS or commanding hardware."""

import json
import math
import os
import sys
import tempfile
from pathlib import Path


def lines(path):
    if path.is_file():
        with path.open(errors="replace") as stream:
            yield from (line.rstrip() for line in stream)


def elbow_response(run):
    """Distinguish a measured recovery from crossing zero in a later route stage."""
    samples = []
    crossing = None
    try:
        for line in lines(run / "tracking.jsonl"):
            row = json.loads(line)
            if row.get("side") != "right":
                continue
            stage = row.get("stage")
            if stage != "supported_rest_recovery" and not samples:
                if stage != "startup":
                    break
                continue
            i = row["names"].index("openarm_right_joint4")
            sample = row["t"], row["q"][i], row["q_ref"][i]
            if not all(map(math.isfinite, sample)) or (samples and sample[0] <= samples[-1][0]):
                return None
            if crossing is None and sample[1] >= 0:
                crossing = dict(stage=stage, measured_rad=sample[1], reference_rad=sample[2])
            if stage == "supported_rest_recovery":
                samples.append(sample)
            elif crossing is not None:
                break
    except (OSError, ValueError, TypeError, AttributeError, IndexError, KeyError):
        return None
    if not samples:
        return None
    start, angle, initial = samples[0]
    end, _, target = samples[-1]
    if angle >= 0:
        return None
    positions = [q for _, q, _ in samples]
    return dict(samples=len(samples), start_rad=angle, end_rad=positions[-1],
                peak_rad=max(positions), reference_rad=target, first_in_range=crossing,
                stalled=(end - start >= 2.0 and initial < 0 < target
                         and all(q == angle for q in positions)))


def preflight_reason(run):
    folder = run / "active-data"
    for line in lines(folder / "capture.log"):
        if line.startswith(
            ("STARTUP_HOLD ", "ValueError:", "RuntimeError:", "TimeoutError:", "ssh:")
        ):
            return line.removeprefix("STARTUP_HOLD ")
    plan = folder / "plan.json"
    if plan.is_file():
        try:
            data = json.loads(plan.read_text())
            for key in (
                "left_view",
                "assisted_pickup",
                "right_transfer",
                "final_descent",
            ):
                section = (
                    data.get(key, {})
                    if key != "final_descent"
                    else data.get("right_transfer", {}).get(key, {})
                )
                if section.get("hold"):
                    return f"{key} {section['hold'][0]}"
        except (ValueError, AttributeError, IndexError, KeyError, TypeError):
            return "無法解析 plan.json"
    return next(
        (
            s
            for s in reversed(list(lines(run / "active-prepare.log")))
            if s.startswith(
                (
                    "ValueError:",
                    "RuntimeError:",
                    "TimeoutError:",
                    "ssh:",
                    "本輪在驅動啟動前停止",
                    "驅動未啟動。",
                )
            )
        ),
        None,
    )


def summarize(run):
    # Do not combine streams. SSH and the NUC record the same events.
    source = run / "nuc-events.log"
    if not source.is_file() or not source.stat().st_size:
        source = run / "events.log"
    stages, repairs, holds, plans = [], [], [], []
    image_holds, route_holds = [], []
    stop = interrupted = cycle = observer = None
    raised = False
    contact = lifted = opened = finished = False
    alignment = None
    swept_segments = 0
    outside = None
    malformed = 0
    for line in lines(source):
        if line.startswith("STOP:"):
            stop = line.removeprefix("STOP:").strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            malformed += 1
            continue
        if not isinstance(row, dict):
            continue
        event = row.get("event")
        stamp = row.get("time")
        if event in (
            "stage",
            "interrupted",
            "cycle_complete",
            "observer_complete",
        ) and isinstance(stamp, (float, int)):
            if stages and stages[-1]["seconds"] is None and stamp >= stages[-1]["time"]:
                stages[-1]["seconds"] = round(stamp - stages[-1]["time"], 3)
            if event == "stage":
                stages.append({"name": row.get("name"), "time": stamp, "seconds": None})
        if event == "interrupted":
            interrupted = row.get("stage") or "unknown"
        elif event == "package_contact":
            contact = True
        elif event == "reached" and row.get("name") == "lift":
            lifted = True
        elif event == "gripper_open_verified":
            opened = True
        elif event == "active_tracking_recovered":
            repairs.append(
                {k: row.get(k) for k in ("phase", "trigger_mm", "brake_error_mm")}
            )
        elif event == "hand_route_hold":
            route_holds.append({k: row[k] for k in ("phase", "time", "required_clear_s", "lift_endpoint") if k in row})
        elif event == "hand_image_gap_hold":
            image_holds.append({"phase": row.get("phase"), "time": stamp})
        elif event == "hand_route_recheck":
            for group in (image_holds, route_holds):
                if group and group[-1].get("phase") == row.get("phase"):
                    group[-1].setdefault("recheck", stamp)
            if route_holds and route_holds[-1].get("recheck") == stamp and "clear_seconds" in row:
                route_holds[-1]["clear_seconds"] = row["clear_seconds"]
        elif event == "active_obstruction_hold":
            holds.append(
                {
                    k: row.get(k)
                    for k in ("phase", "reason", "camera_timing", "rgb_change")
                }
            )
        elif event == "chest_alignment":
            alignment = row
        elif event == "active_swept_volume":
            swept_segments += 1
        elif event == "active_change_outside_route":
            outside = row
        elif event == "active_obstacle_replan" and holds:
            holds[-1]["obstacle"] = row
            holds[-1]["recovery"] = "obstacle"
        elif event == "active_detour_blocked" and holds:
            holds[-1]["detour_rejected"] = row.get("reason")
        elif (
            event == "active_resume"
            and holds
            and holds[-1]["phase"] == row.get("phase")
        ):
            holds[-1]["resume_strategy"] = row.get("strategy")
        elif event == "active_hold_status" and holds:
            holds[-1]["last_status"] = row
        elif event == "active_resume_ready" and holds:
            holds[-1]["resume_ready_ms"] = row.get("elapsed_ms")
        elif event == "active_clear_stationary" and holds:
            holds[-1]["recovery"] = "clear"
            holds[-1]["resumed"] = True
        elif event == "active_hold_low_velocity" and holds:
            holds[-1]["low_velocity_ms"] = row.get("elapsed_ms")
        elif event == "active_plan":
            if (
                holds
                and row.get("op") == "validate"
                and holds[-1]["phase"] == row.get("phase")
                and holds[-1].get("recovery") == "obstacle"
                and "detour_rejected" not in holds[-1]
            ):
                holds[-1]["resumed"] = True
                holds[-1].setdefault("validated_checks", row.get("checks"))
            plans.append(
                {
                    k: row.get(k)
                    for k in ("phase", "op", "strategy", "elapsed_ms", "checks")
                }
            )
        elif event == "observer_raised":
            raised = True
        elif event == "observer_complete":
            observer = row
        elif event in ("observer_stop_latched", "hand_stop_latched"):
            stop = row.get("reason") or event
        elif event == "cycle_complete":
            cycle = row
        elif event == "finished":
            finished = True
    complete = bool(
        finished
        and cycle
        and cycle.get("package_grasps") == 1
        and cycle.get("shelf_releases") == 1
        and cycle.get("returned_to_rest")
        and not (stop or interrupted or malformed)
    )
    if not source.is_file() or not source.stat().st_size:
        stop = preflight_reason(run)
    elbow = elbow_response(run) if source.is_file() else None
    stall = None
    if interrupted == "supported_rest_recovery" and elbow and elbow["stalled"]:
        stall = dict(samples=elbow["samples"], measured_rad=elbow["start_rad"],
                     reference_rad=elbow["reference_rad"])
    return {
        "run": run.name,
        "source": source.name if source.is_file() else None,
        "active_source_manifest": (run / "active-source.sha256").is_file(),
        "tracking_available": (run / "tracking.jsonl").is_file(),
        "last_chest_alignment": alignment,
        "swept_segments": swept_segments,
        "last_outside_route": outside,
        "rgb_hold_image": "rgb-holds.png"
        if (run / "rgb-holds.png").is_file()
        else None,
        "malformed_records": malformed,
        "cycle_complete": complete,
        "observer_raised": raised,
        "observer_returned": bool(
            raised
            and finished
            and observer
            and observer.get("returned_to_rest")
            and not (stop or interrupted or malformed)
        ),
        "interrupted_at": interrupted,
        "right_elbow_recovery": elbow,
        "stalled_elbow": stall,
        "reason": stop,
        "package_contact": contact,
        "lift_reached": lifted,
        "gripper_open_verified": opened,
        "stages": stages,
        "tracking_repairs": repairs,
        "observation_holds": holds,
        "hand_route_holds": route_holds,
        "hand_image_holds": image_holds,
        "plans": plans,
    }


def save(run):
    data = summarize(run)
    path = run / "active-review.json"
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile(dir=run, mode="w", delete=False) as tmp:
        tmp.write(body + "\n")
    os.replace(tmp.name, path)
    if stall := data["stalled_elbow"]:
        print(f"右肘 J4 控制器目標已到 {stall['reference_rad']:.6f} rad，"
              f"{stall['samples']} 筆實測均為 {stall['measured_rad']:.6f} rad，未量到位移。"
              "驅動可能仍在出力，維持支撐，請勿直接重跑。")
    elif (elbow := data["right_elbow_recovery"]) and elbow["peak_rad"] < 0:
        crossing = elbow["first_in_range"]
        later = f"首次入界發生在 {crossing['stage']}。" if crossing else ""
        print(f"右肘 J4 在支撐校正段未入界，實測最高 {elbow['peak_rad']:.6f} rad。{later}")
    label = "控制流程完成" if data["cycle_complete"] else "未確認完成"
    if data["observer_returned"]:
        label = "空手抬臂觀察完成，已回支撐位置"
    print(
        f"本輪{label}，追蹤修正 {len(data['tracking_repairs'])} 次，觀察暫停 {len(data['observation_holds'])} 次，"
        f"偵手暫停 {len(data['hand_route_holds'])} 次（含影像延遲 {len(data['hand_image_holds'])} 次），"
        f"淨空複核通過 {sum('recheck' in h for h in data['hand_route_holds'])} 次。摘要 {path}"
    )


if __name__ == "__main__":
    save(Path(sys.argv[1]))
