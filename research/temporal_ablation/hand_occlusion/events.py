"""Link raw camera visibility, recorded detector status and observed ROS/PhysX times."""

import argparse
import json
from pathlib import Path

from evaluate import write
from pack import lines
from visibility import measure


def first(xs):
    return next(iter(xs), None)


def outcome(base, info):
    name = info["name"]
    root = base / "live" / name
    ev = root / "evidence"
    sim = next(ev.glob("isaac-grasp-*"))
    settings = json.loads((ev / "condition.json").read_text())
    run = dict(
        attempt=info["attempt"],
        trial=name,
        schedule=settings["screen"],
        speed=settings["hand_speed_scale"],
        trigger_m=settings["trigger_x_m"],
        dual=int(settings["dual_reach"]),
        messages=info["messages"],
    )
    run["status"] = info.get("excluded") or ("complete" if info.get("completed") else "aborted")
    run["cause"] = " ".join(info.get("stop", [])).removeprefix("STOP: ")
    if info.get("excluded"):
        log = (ev / "app.log").read_text()
        run["cause"] = (
            "Hold before hand entry"
            if "hand_route_hold" in log
            else "Window capture failed before hand entry"
        )
        return run, []
    times = []
    for row in lines(sim / "preview-exposures.jsonl"):
        if "sim_elapsed_s" not in row:
            continue
        stamp = row["stamp_ns"]
        det = info["detector_frames"].get(str(stamp))
        hands = measure(sim, row)
        summary = dict(
            trial=name,
            t=stamp,
            sim_s=row["sim_elapsed_s"],
            card=int(row["panel_bounds_m"] is not None),
            dual_hidden=int(
                len(hands) == 2 and all(h["category"] == "both_blocked" for h in hands)
            ),
            blocked=int(any(max(h["chest_blocked"], h["wrist_blocked"]) >= 10 for h in hands)),
            detector_known=int(det is not None),
            positive=int(any(det)) if det is not None else None,
            stop_active=int(
                any(a["command_ns"] <= stamp < (a["clear_ns"] or 2**63) for a in info["alerts"])
            ),
        )
        for i in (0, 1):
            h = hands[i] if i < len(hands) else {}
            for k in (
                "category",
                "chest_projected",
                "chest_visible",
                "chest_fraction",
                "wrist_projected",
                "wrist_visible",
                "wrist_fraction",
            ):
                summary[f"h{i}_{k}"] = h.get(k)
        times.append(summary)
    assert times and all(a["t"] < b["t"] for a, b in zip(times, times[1:]))
    groups = []
    for i, row in enumerate(times):
        if row["dual_hidden"]:
            if i == 0 or not times[i - 1]["dual_hidden"]:
                groups.append([])
            groups[-1].append(row)
    hidden = [r for group in groups for r in group]

    def during(t):
        return t is not None and any(g[0]["t"] <= t <= g[-1]["t"] for g in groups)

    motion = [(t, v) for t, v in info["speeds"] if during(t) and v > 0.03]
    release = first(a["clear_ns"] for a in info["alerts"] if during(a["clear_ns"]))
    route = first(
        item
        for item in info["stops"]
        if item.get("fresh_3d") and (item.get("decision") or {}).get("hit")
    )
    enter = info["visitor"][0]["stamp_ns"]
    command = first(a["command_ns"] for a in info["alerts"] if a["command_ns"] >= enter)
    settle = first(a["settled_ns"] for a in info["alerts"] if a["command_ns"] == command)
    contact = min((c["t"] for c in info["contacts"].values()), default=None)
    run.update(
        enter=enter,
        raw=len(times),
        raw_masked=sum(x["blocked"] for x in times),
        raw_dual=len(hidden),
        known_dual=sum(x["detector_known"] for x in hidden),
        positive_dual=sum(x["positive"] or 0 for x in hidden),
        first_dual=first(x["t"] for x in hidden),
        last_dual=hidden[-1]["t"] if hidden else None,
        hidden_windows=len(groups),
        dual_wall_s=sum(g[-1]["t"] - g[0]["t"] for g in groups) * 1.0e-9,
        dual_sim_s=sum(g[-1]["sim_s"] - g[0]["sim_s"] for g in groups),
        stop_count=len(info["alerts"]),
        first_command=command,
        first_settle=settle,
        first_sweep_stop=route["stamp_ns"] if route else None,
        first_contact=contact,
        arm_contact=min(
            (c["t"] for k, c in info["contacts"].items() if k.endswith("_arm")), default=None
        ),
        clear_while_hidden=release,
        first_motion_after_clear=first(t for t, v in motion if release and t >= release),
        moving_feedback_hidden=len(motion),
        max_speed_hidden=max((v for t, v in info["speeds"] if during(t)), default=None),
    )
    return run, times


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    args = p.parse_args()
    results = []
    photos = []
    for path in sorted((args.base / "audit").glob("[0-9]*.json")):
        run, frames = outcome(args.base, json.loads(path.read_text()))
        results.append(run)
        photos += frames
    folder = args.base / "analysis"
    folder.mkdir(exist_ok=True)
    cols = list(dict.fromkeys(k for row in results for k in row))
    write(folder / "attempts.csv", [{k: r.get(k) for k in cols} for r in results])
    write(folder / "visibility.csv", photos)
