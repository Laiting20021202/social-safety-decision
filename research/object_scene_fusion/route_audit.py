"""Offline comparison only. Reads Isaac hand-route data and never sends commands."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

GRASP = Path(__file__).resolve().parents[2] / "hardware/retail_grasp"
sys.path[:0] = [str(GRASP), str(GRASP / "single")]
from active.hand_stop import FRESH_NS, Guard, HandStop
from active.sweep import RouteSweep
from active.temporal_control import MAX_MAP_AGE_NS
from active.vision import CORNERS, vertices
from active.worker import grasp_transform
from hand_tracks import Tracks, components
from kinematics import Model
from route import JOINTS, LEFT_FINGER, SHELF
from taught import load_route

TIP_LINK = SHELF["tip_link"]


def projection(folder, meshes):
    xml = (folder / "model/native.urdf").read_text()
    links = vertices(xml, meshes)
    links.append(("openarm_left_hand", CORNERS * [0.10, 0.10, 0.08] + [0, 0, 0.035]))
    return SimpleNamespace(
        model=Model(xml), links=links, bag=grasp_transform(load_route()["packets"][0])
    )


def compare(folder, meshes):
    mount = np.array(json.loads((folder / "wrist-mount.json").read_text()))
    project = projection(folder, meshes)
    tracks = [Tracks(), Tracks()]
    previous = -1
    for i, filename in enumerate(sorted(folder.glob("sample-*.json")), 1):
        row = json.loads(filename.read_text())
        with np.load(filename.with_suffix(".npz"), allow_pickle=False) as data:
            q, tick = data["q"], int(data["tick"])
            if not (
                i == row["seq"] == int(data["seq"]) and previous < tick == row["tick"]
            ):
                raise ValueError(f"Sequence mismatch at {filename}")
            previous = tick
            stamps = data["camera_stamps_ns"].tolist()
            if stamps[0] != stamps[1] or q.shape != (16,):
                raise ValueError("Expected paired Isaac exposures and q16")
            frames = project.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
            wrist = (
                np.linalg.solve(
                    frames["openarm_body_link0"], frames["openarm_left_hand"]
                )
                @ mount
            )
            residual = float(np.max(np.abs(wrist - data["wrist_pose"])))
            age = row["exposure_age_ms"]
            fresh = age is not None and 0 <= age <= min(FRESH_NS, MAX_MAP_AGE_NS) / 1e6
            decision = "missing"
            paired = filename.with_name(filename.stem + "-rgbd.npz")
            if paired.exists() and residual < 1e-4:
                with np.load(paired, allow_pickle=False) as masks:
                    hand = masks["hand"]
                if (
                    hand.shape != (2, 360, 640)
                    or hand.sum((1, 2)).tolist() != row["hand_pixels"]
                ):
                    raise ValueError(f"Inconsistent masks at {filename}")
                # Use semantic service time as a proxy for the standalone watch's
                # arrival lag. The two processes do not share a wall clock trace.
                horizon = 1.15 + row["semantic_elapsed_ms"] / 1000
                boxes = [
                    [
                        v["rect"]
                        for v in tr.update(stamp, components(mask), horizon=horizon)
                    ]
                    for tr, stamp, mask in zip(tracks, stamps, hand)
                ]
                decision = "no-mask"
                if any(boxes):
                    project.lf = q[-1]
                    project.wrist_rgb = {
                        "hand_from_wrist": mount,
                        "size": [360, 640],
                        "K": data["wrist_K"],
                    }
                    chest = {
                        "K": data["chest_K"],
                        "base_from_chest": data["chest_pose"],
                        "size": [360, 640],
                    }
                    path = data["path"]
                    points = np.column_stack((np.tile(q[:7], (len(path), 1)), path))
                    guard = Guard("/tmp/openarm-hand-rgb-Replay00")
                    guard.route = RouteSweep(
                        project, chest, points, bool(data["loaded"])
                    )
                    guard.pose, guard.polling_transit = q[:15].tolist(), True
                    wrist_boxes = (
                        [[stamps[1], [stamps[1], q.tolist()], boxes[1]]]
                        if boxes[1]
                        else []
                    )
                    try:
                        guard.assess(boxes[0], wrist_boxes)
                        decision = "planned" if guard.paused else "outside"
                    except HandStop as exc:
                        decision = "latched"
                        if not guard.conflict:
                            raise ValueError("Unexpected guard configuration") from exc
            yield {
                "seq": i,
                "tick": tick,
                "action": row["action"],
                "resumed": row.get("resumed", False),
                "predicted": row.get("conflict_s") is not None,
                "unknown": row.get("unknown_in_route"),
                "projected": row.get("projected_2d_blocked"),
                "static": row.get("static_3d_blocked"),
                "guard_geometry": decision,
                "fk_error": residual,
                "age_ms": age,
                "fresh": fresh,
                "live": row["live_action"],
            }


def audit(folder, meshes, output):
    data = json.loads((folder / "summary.json").read_text())
    rows = list(compare(folder, meshes))
    if not rows or len(rows) != len(data["observations"]):
        raise ValueError("Missing observations")
    if any(
        r["action"] != item["action"] or r["tick"] != item["tick"]
        for r, item in zip(rows, data["observations"])
    ):
        raise ValueError("Physics trace and decision stream disagree")
    with output.open("x", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    ages = [r["age_ms"] for r in rows if r["age_ms"] is not None]
    trace = list(folder.glob("seed-*-trace.json"))
    if trace:
        records = json.loads(trace[0].read_text())
        for stop in data["stops"]:
            if "resume_tick" not in stop:
                continue
            tick = stop["resume_tick"]
            start = next(r for r in records if r[0] >= tick)
            end = next(
                (r[0] for r in records if r[0] > tick and r[2] != "carry"),
                records[-1][0] + 1,
            )
            stop["reference_tick"] = start[0]
            stop["motion_tick"] = next(
                (
                    r[0]
                    for r in records
                    if tick < r[0] < end
                    and max(abs(np.asarray(r[3]) - start[3])) > 0.01
                ),
                None,
            )
    return {
        "run": folder.name,
        "scenario": data["hand_scenario"],
        "n": len(rows),
        "decisions": Counter(r["action"] for r in rows),
        "geometry": Counter(r["guard_geometry"] for r in rows),
        "counts": {
            key: sum(bool(r[key]) for r in rows)
            for key in ("fresh", "unknown", "predicted", "projected", "static")
        },
        "live": Counter(r["live"] for r in rows),
        "max_fk_error": max(r["fk_error"] for r in rows),
        "age_ms_p50_p95": np.percentile(ages, [50, 95]).tolist() if ages else None,
        "stops": data["stops"],
        "passed": data["physics_passed"],
        "placement": data["placement_completed"],
        "human_contacts": data.get("human_contact_pairs"),
        "failure": data.get("failure"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "meshes", "output_csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.folder, args.meshes, args.output_csv), indent=2, allow_nan=False
        )
    )
