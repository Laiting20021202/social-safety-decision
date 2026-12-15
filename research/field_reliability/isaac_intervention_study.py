"""Review the fixed cohort and fill only missing independently recorded visitor reaches."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from isaac_hand_evidence import json_lines
from review_isaac_hand_trials import hand_endpoint
from run_isaac_hand_trials import campaign_provenance, run_one, schedule, score_run


def route_verified(evidence, route_id):
    if not isinstance(route_id, str) or not re.fullmatch(r"[a-f0-9]{64}", route_id):
        return False
    path = next(evidence.glob(f"direct-grasp-*/sweep-{route_id}.npz"), None)
    if path is None:
        return False
    with np.load(path) as sweep:
        return hashlib.sha256(sweep["joints"].tobytes()).hexdigest() == route_id


def review_case(case, batch, *, metrics=None):
    if metrics is None:
        metrics = score_run(case)
    evidence = case / "evidence"
    device_log = next(evidence.glob("isaac-grasp-*/isaac.log"), None)
    entry = next((row for row in json_lines(device_log) if row.get("event") == "visitor_enter"), None) if device_log else None
    speed = metrics["hand_speed_scale"]
    enrolled = bool(entry and entry.get("hand_speed_scale") == speed)
    tcp = (entry.get("trigger_m") or []) if entry else []
    trigger_ok = bool(len(tcp) == 3 and np.isfinite(tcp).all() and tcp[0] >= metrics["trigger_x_m"]
                      and abs(tcp[1] + .233) <= .035 and abs(tcp[2] - .378) <= .040)
    trigger_route = route_verified(evidence, entry.get("route_id")) if entry else False
    command = metrics.get("first_stop_command") or {}
    decision = command.get("decision") or {}
    stamps = decision.get("source_ns") or []
    hit_box = (decision.get("hit") or {}).get("box")
    overlap = [record for record in metrics.get("mesh_overlap", [])
               if stamps and record["exposure_ns"] == min(stamps)]
    # Older metrics retained only the emitted IoUs. The single box is unambiguous.
    stop_iou = next((record["volume_iou"] for record in overlap
                     if record.get("box_index", 0 if len(overlap) == 1 else None) == hit_box
                     and hit_box is not None), None)
    stop_route = route_verified(evidence, decision.get("route_id")) if command else False
    approach = metrics.get("hand_approach") or {}
    steps = approach.get("physics_steps")
    timing_ok = steps == {1.: 128, 2.: 64}.get(speed)
    passed = bool(enrolled and trigger_ok and trigger_route and timing_ok and hand_endpoint(metrics))
    clear = metrics.get("localized_clear_example") or {}
    clear_route = route_verified(evidence, clear.get("route_id")) if clear else False
    if metrics["condition"] == "inside":
        passed = passed and stop_route and stop_iou is not None and stop_iou > 0.
    elif "localized_clear_example" in metrics:
        passed = passed and clear_route
    completed = metrics["completed"]
    if not enrolled:
        reason = "伸手前中止" if not entry else "來手速度與設定不符"
    elif metrics.get("analysis_error") or metrics["missing_topics"]:
        reason = "必要量測或原始袋判讀不完整"
    elif not (trigger_ok and trigger_route and timing_ok):
        reason = "觸發點、來手步數或路線證據未達標"
    elif metrics.get("contacts"):
        reason = "訪客手接觸"
    elif metrics["condition"] == "outside" and command:
        reason = "區外手部誤停"
    elif not passed and metrics.get("arm_speed_verified") is False:
        reason = "搬運臂速量測未達標"
    elif not passed and metrics.get("first_detection_ns") is None:
        reason = "手部未辨識"
    elif not passed and not metrics.get("valid_3d_checks"):
        reason = "沒有新鮮 E 定位與 F 路線判定"
    elif not passed and metrics["condition"] == "inside" and command and stop_iou == 0.:
        reason = "停令使用的 E 框與同曝光真手分離"
    elif not passed and metrics["condition"] == "outside":
        reason = "區外定位或續行判準未達標"
    elif not passed:
        reason = "區內同曝光定位、路徑判定或停穩未達標"
    elif not completed:
        reason = "取放退回未完成"
    else:
        reason = ""
    latency = metrics.get("latency_ms", {})
    pairs = [record["volume_iou"] for record in metrics.get("mesh_overlap", [])]
    cameras = metrics.get("rgb_positive_packets_during_visit", {})
    return dict(id=case.name, batch=batch, side=metrics["side"], condition=metrics["condition"],
                hand_speed_scale=speed, visitor_enrolled=enrolled, trigger_tcp_m=tcp,
                trigger_route_verified=trigger_route, hand_physics_steps=steps, hand_passed=passed,
                hand_approach_sim_s=approach.get("simulation_s"), hand_approach_wall_s=approach.get("wall_s"),
                hand_approach_mean_speed_m_s=approach.get("mean_net_speed_m_s"),
                completed=completed, whole_success=passed and completed, primary_reason=reason,
                task_stop=" / ".join(metrics["stop"]), arm_speed_verified=metrics.get("arm_speed_verified"),
                first_visible_ns=metrics.get("first_visible_ns"), first_detection_ns=metrics.get("first_detection_ns"),
                first_f_decision_ns=metrics.get("first_fresh_check_ns"), first_stop_ns=command.get("stamp_ns"),
                settled_ns=metrics.get("settled_ns"), first_contact_ns=metrics.get("first_visitor_contact_sample_ns"),
                stop_source_ns=min(stamps) if stamps else None, stop_box_iou=stop_iou,
                stop_box_index=hit_box, stop_route_id=decision.get("route_id"),
                hand_mesh_pairs=len(pairs), trial_median_hand_box_iou=float(np.median(pairs)) if pairs else None,
                stop_route_verified=stop_route, min_fingertip_distance_mm=(metrics.get("mesh_to_fingertip") or {}).get("distance_mm"),
                chest_rgb_positive_packets=cameras.get("camera1"), wrist_rgb_positive_packets=cameras.get("fixed_left"),
                dual_rgb_localized_clear=metrics.get("dual_rgb_localized_clear"),
                localized_clear_ns=clear.get("stamp_ns"), localized_clear_route_id=clear.get("route_id"),
                localized_clear_route_verified=clear_route,
                first_visible_to_detection_ms=latency.get("visible_to_detection"),
                detection_to_first_f_check_ms=latency.get("detection_to_fresh_check"),
                f_check_to_stop_ms=latency.get("f_check_to_stop"), stop_to_settle_ms=latency.get("stop_to_settle"),
                image_gap_holds=len(metrics.get("image_gap_holds", [])), bag_messages=metrics["bag_messages"],
                raw_bag=str(case / "bag"))


def condition_key(row):
    return row["side"], row["condition"], row["hand_speed_scale"]


def write_study(rows, output):
    attempts = Counter(condition_key(row) for row in rows)
    enrolled = Counter()
    passed = Counter()
    whole = Counter(condition_key(row) for row in rows if row["whole_success"])
    for row in rows:
        key = condition_key(row)
        row["included_in_intervention_rate"] = row["visitor_enrolled"] and enrolled[key] < 10
        if row["included_in_intervention_rate"]:
            enrolled[key] += 1
            passed[key] += row["hand_passed"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "all-attempts.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "all-attempts.tmp").replace(output / "all-attempts.csv")
    text = [
        "# OpenArm Isaac 手部介入與整輪取放結果", "",
        f"共 {len(rows)} 筆正式嘗試，整輪成功 {sum(row['whole_success'] for row in rows)} 筆。",
        f"已核對來手 {sum(enrolled.values())} 次，手部判準通過 {sum(passed.values())} 次。", "",
        "整輪成功須同時通過手部判準及取袋、上架、退回。正式嘗試含伸手前中止與補測。",
        "介入分母為各組可獨立證明來手的試次。雙 RGB 觀測暫停另列註記。",
        "區內需有同曝光 E 框與真手重疊、經驗證的剩餘路線相交停令、接觸前停穩。", "",
        "| 來向 | 區域 | 手速 | 全部嘗試 | 已核對來手 | 手部達標 | 整輪成功 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for side, condition, speed in sorted(attempts):
        key = side, condition, speed
        text.append(f"| {'左' if side == 'left' else '右'} | {'區內' if condition == 'inside' else '區外'} "
                    f"| {speed:g}× | {attempts[key]} | {enrolled[key]} | {passed[key]} | {whole[key]} |")
    dual_clear = sum(row["condition"] == "outside" and row["hand_passed"]
                     and bool(row["dual_rgb_localized_clear"]) for row in rows)
    text.extend(("", f"區外通過試次中有 {dual_clear} 輪同一幀雙 RGB 有手框、E 框與真手重疊、F 判定區外且綠燈期間持續移動。"))
    text.extend(("", "## 介入時間與幾何", "",
                 "| 量測 | 有效輪數 | 最小值 | 中位數 | P95 |", "|---|---:|---:|---:|---:|"))
    for key, label in (
        ("first_visible_to_detection_ms", "入鏡至辨識（ms）"),
        ("detection_to_first_f_check_ms", "辨識至首筆有效 F 檢查（ms）"),
        ("f_check_to_stop_ms", "相交判定至停令（ms）"),
        ("stop_to_settle_ms", "停令至停穩（ms）"),
        ("min_fingertip_distance_mm", "停穩時手至最近指尖（mm）"),
        ("trial_median_hand_box_iou", "逐輪同曝光手框 IoU 中位數"),
    ):
        values = [row[key] for row in rows if row["included_in_intervention_rate"] and row[key] is not None]
        if values:
            text.append(f"| {label} | {len(values)} | {min(values):.3f} | {np.median(values):.3f} | {np.percentile(values, 95):.3f} |")
        else:
            text.append(f"| {label} | 0 | — | — | — |")
    if reasons := Counter(row["primary_reason"] for row in rows if row["primary_reason"]):
        text.extend(("", "## 主要失敗類別", ""))
        for label, count in reasons.most_common():
            text.append(f"- {label} {count} 筆。")
    text.extend(("", "逐輪表保留原始 bag 位置、TCP 觸發點、物理步數、延遲、停穩指尖距離及中止原因。", ""))
    (output / "study-summary.tmp").write_text("\n".join(text))
    (output / "study-summary.tmp").replace(output / "study-summary.md")
    print(f"Recorded {len(rows)} attempts, {sum(enrolled.values())} verified visitor reaches.", flush=True)
    return enrolled


def write_pouch_geometry(rows, output):
    frames = []
    for row in rows:
        metrics = score_run(Path(row["raw_bag"]).parent)
        frames.extend(dict(trial=row["id"], **frame) for frame in metrics.get("pouch_geometry", []))
    if not frames:
        return
    with (output / "pouch-geometry.tmp").open("w", newline="") as stream:
        fieldnames = list(dict.fromkeys(key for frame in frames for key in frame))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frames)
    (output / "pouch-geometry.tmp").replace(output / "pouch-geometry.csv")
    report = [
        "# Isaac 包裝袋框精度", "",
        "以已觀測的追蹤袋框和相差最多 65 ms 的 PhysX 袋面比較。各欄的 XYZ 為袋框局部座標，呈現單面最多漏包與名義框每側多出的半徑。", "",
        "| 階段 | 觀測幀 | 來源輪數 | 中心誤差中位數／P95 mm | 漏包 P95 XYZ mm | 多包中位數 XYZ mm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for phase in sorted({frame["phase"] for frame in frames}):
        views = [frame for frame in frames if frame["phase"] == phase]
        centers = [frame["center_error_mm"] for frame in views]
        missed = np.percentile([frame["undercoverage_mm"] for frame in views], 95, axis=0)
        extra = np.median([frame["extra_extent_mm"] for frame in views], axis=0)
        axes = lambda values: "／".join(f"{value:.2f}" for value in values)
        report.append(f"| {phase} | {len(views)} | {len({frame['trial'] for frame in views})} | "
                      f"{np.median(centers):.2f}／{np.percentile(centers, 95):.2f} | {axes(missed)} | {axes(extra)} |")
    report.extend(("", "落座要求 4 mm。袋面中心與框邊誤差都應對照該公差，再與獨立的夾取點和近層板淨空量測一併判讀。", ""))
    (output / "pouch-geometry-report.tmp").write_text("\n".join(report))
    (output / "pouch-geometry-report.tmp").replace(output / "pouch-geometry-report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fill", action="store_true")
    parser.add_argument("--site", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    formal = args.formal.resolve()
    supplement = args.supplement.resolve()
    if formal.is_relative_to(supplement) or supplement.is_relative_to(formal):
        parser.error("The formal and supplemental archives must be separate")
    planned = schedule("formal")
    ids = [f"formal-{repeat:02d}-{side}-{condition}-hand-{speed:g}x" for repeat, side, condition, speed in planned]
    with (formal / "trial-results.csv").open(newline="") as stream:
        observed = [row["id"] for row in csv.DictReader(stream)]
    if not observed or observed != ids[:len(observed)]:
        raise ValueError("The formal archive does not follow its assigned order")
    rows = [review_case(formal / name, "formal") for name in observed]
    extra = sorted(supplement.glob("formal-extra-*/evidence/run.json"))
    rows.extend(review_case(path.parent.parent, "supplement") for path in extra)
    enrolled = write_study(rows, args.output)
    if not args.fill:
        write_pouch_geometry(rows, args.output)
        return
    if len(observed) != len(ids) or args.site is None or args.scratch is None:
        parser.error("--fill requires all 80 scheduled attempts, --site and --scratch")
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(supplement) or supplement.is_relative_to(scratch):
        parser.error("The scratch and supplemental archives must be separate")
    supplement.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    original = json.loads((formal / "formal-provenance.json").read_text())
    arm_speed = original["arm_speed_scale"]
    trigger_x = original["trigger_x_m"]
    current, _ = campaign_provenance(args.site, arm_speed, trigger_x)
    manifest = supplement / "formal-provenance.json"
    if current != original or (manifest.exists() and json.loads(manifest.read_text()) != original):
        raise ValueError("Supplemental trials require the formal experiment's runtime, model and scoring version")
    if extra and not manifest.exists():
        raise ValueError("Previously recorded supplemental trials lack the formal runtime provenance")
    manifest.write_text(json.dumps(original, indent=2) + "\n")
    expected = Counter((side, condition, speed) for _, side, condition, speed in planned)
    sequence = max((int(path.name.split("-")[2]) for path in supplement.glob("formal-extra-*")), default=0)
    while deficits := expected - enrolled:
        for (side, condition, speed), count in deficits.items():
            for _ in range(count):
                sequence += 1
                name = f"formal-extra-{sequence:03d}-{side}-{condition}-hand-{speed:g}x"
                case = supplement / name
                settings = dict(id=name, side=side, condition=condition, hand_speed_scale=speed,
                                arm_speed_scale=arm_speed, trigger_x_m=trigger_x, video=False)
                saved = run_one(settings, scratch / name, case, args.site)
                rows.append(review_case(case, "supplement"))
                enrolled = write_study(rows, args.output)
                if saved["interrupted"]:
                    return
    write_pouch_geometry(rows, args.output)


if __name__ == "__main__":
    main()
