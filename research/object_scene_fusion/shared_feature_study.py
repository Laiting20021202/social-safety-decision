#!/usr/bin/env python3
"""Fit shared Temporal features on training episodes and score hidden episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
from sim3d.dual_bridge import frames
from sim3d.shared_semantics import feature_pixels, fit, usable_mask
from sim3d.temporal_pair import FEATURE_ARRAYS, FEATURE_DIM, TemporalPair


def records(run):
    return json.loads((run / "summary.json").read_text())["samples"]


def extract(run, out):
    with TemporalPair() as worker, (out / "features.jsonl").open("w") as log:
        episode = None
        for row in records(run):
            if episode != row["episode"]:
                worker.reset("new_capture_episode")
                episode = row["episode"]
            stem = f"sample-{row['seq']:03d}.npz"
            with np.load(run / stem) as saved:
                sample = dict(saved)
            result = worker.infer(frames(sample), sample["q"], features=True)
            row = {
                **row,
                "processed": result["processed"],
                "failure": result["failure"],
                "elapsed_ms": result["elapsed_ms"],
                "inference_ms": result.get("inference_ms"),
                "memory_reused": result["sequence"]["memory_reused"],
            }
            if result["processed"]:
                np.savez_compressed(
                    out / stem,
                    **{k: result[k] for k in FEATURE_ARRAYS},
                    K=result["K"],
                    T=result["T"],
                    classes=result["classes"],
                )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()


def annotations(run, sample, feature):
    with np.load(run / "audit" / sample) as data:
        instance = feature_pixels(data["labels"], feature["image_uv"])
    target = np.where(instance == 3, 2, np.where(instance == 255, 255, instance > 0))
    return instance, target


def fit_score(run, features, out, teacher):
    tensors, labels = [], []
    rng = np.random.default_rng(24)
    groups = records(run)
    for row in groups:
        name = f"sample-{row['seq']:03d}.npz"
        if row["stage"] != "train" or not (features / name).is_file():
            continue
        with np.load(features / name) as d:
            _instance, grouped = annotations(run, name, d)
            for c in (0, 1, 2):
                index = np.flatnonzero(grouped.ravel() == c)
                selected = rng.choice(index, min(128, len(index)), replace=False)
                tensors.append(d["descriptors"].reshape(-1, FEATURE_DIM)[selected])
                labels.append(np.full(len(selected), c))
    weights = fit(np.concatenate(tensors), np.concatenate(labels))
    np.savez_compressed(out / "shared-semantic-head.npz", **weights)
    test = []
    total = np.zeros((3, 3), int)
    teacher_confusion = np.zeros((2, 2), int)
    for row in groups:
        if row["stage"] != "test":
            continue
        name = f"sample-{row['seq']:03d}.npz"
        if not (features / name).is_file():
            test.append({**row, "processed": False})
            continue
        with np.load(features / name) as feature:
            truth_ids, truth = annotations(run, name, feature)
            pred = usable_mask(feature, weights)
            valid = (truth != 255) & (pred != 255)
            confusion = np.bincount(
                (3 * truth[valid] + pred[valid]).astype(int), minlength=9
            ).reshape(3, 3)
            total += confusion
            report = {**row, "processed": True, "confusion": confusion.tolist()}
            for category, key in [(1, "first_hand"), (2, "second_hand")]:
                mask = (truth_ids == category) & valid
                report[key] = int(mask.sum()), int((mask & (pred == 1)).sum())
            if teacher is not None and (teacher / name).is_file():
                with np.load(teacher / name) as masks:
                    sam = feature_pixels(masks["mask"], feature["image_uv"])
                keep = valid & (sam != 255)
                teach = np.bincount(
                    2 * (truth[keep] == 1).astype(int) + (sam[keep] > 0).astype(int),
                    minlength=4,
                ).reshape(2, 2)
                teacher_confusion += teach
                report["separate_sam3_hand_confusion"] = teach.tolist()
            np.savez_compressed(out / name, labels=pred)
            test.append(report)
    result = {
        "trained_cells": np.bincount(np.concatenate(labels), minlength=3).tolist(),
        "confusion": total.tolist(),
        "separate_sam3_hand_confusion": teacher_confusion.tolist()
        if teacher is not None
        else None,
        "held_out": test,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "held_out"}))


def separate(run, out):
    from sim3d.semantic import SemanticPair

    with SemanticPair() as model, (out / "timing.jsonl").open("w") as log:
        for row in records(run):
            if row["stage"] != "test":
                continue
            name = f"sample-{row['seq']:03d}.npz"
            with np.load(run / name) as data:
                inputs = frames(dict(data))
            report = model.infer(inputs)
            views = report["views"]
            processed = all(v["processed"] for v in views)
            if processed:
                np.savez_compressed(
                    out / name,
                    mask=np.stack([v["hand_mask"] for v in views]).astype("u1"),
                )
            log.write(
                json.dumps(
                    {
                        "seq": row["seq"],
                        "processed": processed,
                        "ms": report.get("elapsed_ms"),
                        "view_ms": [v.get("latency_ms") for v in views],
                    }
                )
                + "\n"
            )
            log.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("extract", "score", "separate"))
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--teacher", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "extract":
        extract(args.run, args.out)
    elif args.mode == "separate":
        separate(args.run, args.out)
    else:
        if args.features is None:
            p.error("score requires --features")
        fit_score(args.run, args.features, args.out, args.teacher)


if __name__ == "__main__":
    main()
