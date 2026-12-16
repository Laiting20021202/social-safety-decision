"""Score fixed shelf and individual moving hands after all predictions are frozen."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from diagnostics import coverage_at_count
from isaac_hand_evidence import hand_overlap
from scipy.optimize import linear_sum_assignment
from score import MODES, bounds_iou, reference

from pack import lines
from shadow import Shadow
from visibility import KEYS, measure


def assign(hands, boxes):
    # Dummy columns permit unmatched targets without assigning a zero-overlap box.
    mat = np.zeros((len(hands), len(boxes) + len(hands)))
    for i, h in enumerate(hands):
        for j, b in enumerate(boxes):
            mat[i, j] = bounds_iou(b, h["lo"], h["hi"])
    rows, cols = linear_sum_assignment(-mat)
    return {i: (j, float(mat[i, j])) for i, j in zip(rows, cols) if mat[i, j] > 0}


def hand_scores(truth, hands, triangles, predictions):
    stamp = truth["stamp_ns"]
    matches = {mode: assign(hands, boxes) for mode, boxes in predictions.items()}
    results = []
    for i, h in enumerate(hands):
        selected = [(mode, predictions[mode][a[i][0]]) for mode, a in matches.items() if i in a]
        mesh = {}
        if selected:
            packet = {"stamps": [stamp, stamp], "boxes_m": [box for mode, box in selected]}
            rows = hand_overlap(
                [{"hand_voxels": packet}],
                {stamp: {"hand_vertices_m": truth[KEYS[i]]}},
                triangles[i],
            )
            mesh = {selected[x["box_index"]][0]: x for x in rows}
        for mode, a in matches.items():
            j, iou = a.get(i, (None, 0.0))
            if j is not None:
                box = np.asarray(predictions[mode][j])
                error = float(np.linalg.norm(box.mean(0) - 0.5 * (h["lo"] + h["hi"])) * 1000)
            else:
                error = None
            rec = {k: v for k, v in h.items() if k not in ("lo", "hi", "original_pixels")}
            rec.update(
                mode=mode,
                box=j,
                box_iou=iou,
                hit25=int(iou >= 0.25),
                any_hit=int(iou > 0),
                mesh_iou=mesh.get(mode, {}).get("volume_iou", 0.0),
                mesh_recall=mesh.get(mode, {}).get("hand_coverage", 0.0),
                error_mm=error,
            )
            results.append(rec)
    return results, matches


def shelf(pred, sim, n):
    device = json.loads((sim / "device.json").read_text())
    deck = next(lines(sim / "physics.jsonl"))["deck_z_m"]
    roi, target, near, neighbours, front = reference(*device["print_size_m"], deck)
    with np.load(pred / "outputs.npz") as z:
        data = {
            k: z[k].reshape(n, -1)[:, roi]
            for k in z.files
            if k.endswith(("_mem", "_class")) or k == "surface"
        }
    assert np.array_equal(data["surface"], data["off_mem"])
    assert np.array_equal(data["surface"], data["features_mem"])
    result = []
    for i in range(n):
        masks = {mode: data[mode + "_mem"][i] > 76 for mode in MODES}
        draws = min(int(m.sum()) for m in masks.values())
        row = {}
        for mode, mask in masks.items():
            counts = (neighbours.T @ mask.astype(float)).astype(int)
            stock = data[mode + "_class"][i] == 2
            row[mode] = dict(
                cover=float((counts > 0).mean()),
                equal_count_cover=coverage_at_count(int(mask.sum()), draws, counts),
                points=int(mask.sum()),
                equal_n=draws,
                near=int((near & mask).sum()),
                off_surface=int((~near & mask).sum()),
                semantic_iou=float((stock & target).sum() / (stock | target).sum()),
            )
        result.append(row)
    return result


def write(path, records):
    assert records
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def evaluate(base, key):
    pred = base / "predictions" / key
    info = json.loads((base / "audit" / f"{key}.json").read_text())
    src = json.loads((base / "inputs" / key / "inputs.json").read_text())
    assert info["name"] == src["trial"] and info["visitor"][0]["stamp_ns"] == src["enter"]
    ev = base / "live" / info["name"] / "evidence"
    sim = next(ev.glob("isaac-grasp-*"))
    direct = next(ev.glob("direct-grasp-*"))
    logged = {
        r["stamps"][0]: r for r in lines(ev / "rviz.log") if r.get("event") == "hand_inference"
    }
    route = Shadow(direct, info["visitor"][0]["route_id"], src["frames"][0]["q"][-1])
    times = {f["t"] for f in src["frames"] if not f["warm"]}
    truth = {
        r["stamp_ns"]: r
        for r in lines(sim / "preview-exposures.jsonl")
        if r["stamp_ns"] in times and "sim_elapsed_s" in r
    }
    triangles = [np.load(p / "hand-triangles.npy") for p in (sim, sim / "other") if p.exists()]
    records = json.loads((pred / "record.json").read_text())
    slots = shelf(pred, sim, len(records))
    scenes, targets, updates = [], [], []
    last = None
    for f, r, stock in zip(src["frames"], records, slots, strict=True):
        t = f["t"]
        assert t == r["t"]
        if f["warm"] or t not in truth:
            continue
        actual = truth[t]
        hands = measure(sim, actual)
        assert len(hands) == len(triangles)
        log = logged.get(t)
        assert f["worker"] == (log is not None)
        labels = [h["category"] for h in hands]
        both = len(labels) == 2 and all(x == "both_blocked" for x in labels)
        blocked = any(max(h["chest_blocked"], h["wrist_blocked"]) >= 10 for h in hands)
        base_row = dict(
            trial=src["trial"],
            schedule=info["screen"],
            t=t,
            sim_s=actual["sim_elapsed_s"],
            card=int(actual["panel_bounds_m"] is not None),
            blocked=int(blocked),
            dual_hidden=int(both),
            logged=int(f["logged"]),
            chest_2d=len(f["boxes"][0]),
            wrist_2d=len(f["boxes"][1]),
        )
        for mode in MODES:
            scenes.append(dict(**base_row, mode=mode, **stock[mode]))
        if not f["logged"]:
            continue
        observed = log["finished_ns"] if log else None
        predictions = {mode: r[mode]["boxes"] for mode in MODES}
        assert log or not any(f["boxes"]), "Cannot infer live boxes for an unlogged positive"
        predictions["live"] = log["boxes_m"] if log else []
        if predictions["on"]:
            last = (t, predictions["on"])
        predictions["carry450"] = last[1] if last and 0 <= t - last[0] <= 450_000_000 else []
        scored, matches = hand_scores(actual, hands, triangles, predictions)
        targets.extend(dict(**base_row, **item) for item in scored)
        route.progress(f)
        if any(
            c["route_id"] != info["visitor"][0]["route_id"] and src["enter"] < c["stamp_ns"] <= t
            for c in info["checked"]
        ):
            route.offset = None
        for mode, boxes in predictions.items():
            status = route.score(f, r[mode], observed) if mode in MODES else None
            updates.append(
                dict(
                    **base_row,
                    mode=mode,
                    boxes=len(boxes),
                    matched25=sum(x >= 0.25 for j, x in matches[mode].values()),
                    unmatched=len(boxes) - len(matches[mode]),
                    both25=int(
                        len(hands) == 2 and sum(x >= 0.25 for j, x in matches[mode].values()) == 2
                    ),
                    worker_age_ms=(observed - t) / 1e6 if observed else None,
                    route_start=route.offset,
                    shadow=status,
                    exact_live_match=int(boxes == predictions["live"]) if log else None,
                )
            )
    dest = base / "scores"
    dest.mkdir(exist_ok=True)
    for name, records in (("scene", scenes), ("hands", targets), ("updates", updates)):
        if records:
            write(dest / f"{key}-{name}.csv", records)
    print(
        key,
        src["trial"],
        "truth",
        len(truth),
        "of",
        len(times),
        "logged",
        len(updates) // 6,
        "dual occlusion",
        sum(x["dual_hidden"] for x in updates if x["mode"] == "on"),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("only", type=int, nargs="*")
    args = p.parse_args()
    for pred in sorted((args.base / "predictions").glob("[0-9]*/record.json")):
        if not args.only or int(pred.parent.name) in args.only:
            evaluate(args.base, pred.parent.name)
