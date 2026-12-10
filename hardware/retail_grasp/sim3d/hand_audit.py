"""Offline single-hand box audit. Instance IDs never enter the motion process."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]
from sim3d.hand_view import HandView


def overlap(a, b):
    lower = np.maximum(a[:2], b[:2])
    upper = np.minimum(a[2:], b[2:])
    intersection = np.maximum(0, upper - lower).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    return float(intersection / union)


def score(labels, boxes):
    if np.any(labels == 2):
        raise ValueError("Single-hand audit cannot score a second hand")
    y, x = np.where(labels == 1)
    if not len(x):
        return dict(pixels=0, boxes=len(boxes), iou=None, track=None)
    reference = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
    iou, track = max(
        ((overlap(reference, np.asarray(rect)), number) for number, rect in boxes),
        default=(0.0, None),
    )
    return dict(pixels=len(x), boxes=len(boxes), iou=iou, track=track)


def metrics(stream):
    visible = [row for row in stream if row["pixels"]]
    scores = [row["iou"] for row in visible]
    return dict(
        visible=len(visible),
        iou_at_least_half=sum(v >= 0.5 for v in scores),
        median_iou=float(np.median(scores)) if visible else None,
        matched_ids=sorted({r["track"] for r in visible if r["iou"] >= 0.5 and r["track"] is not None}),
        false_positive_frames=sum(not r["pixels"] and r["boxes"] > 0 for r in stream),
    )


def localization_counts(observations):
    """Count exposures once even when both stereo and legacy estimates exist."""
    localized = moving = 0
    for row in observations:
        stereo = row.get("stereo_landmarks") or {}
        hands = [*row.get("hands", []), *stereo.get("hands", [])]
        localized += bool(hands)
        moving += any(h.get("velocity_m_s", h.get("velocity")) is not None for h in hands)
    return dict(localized_frames=localized, velocity_frames=moving)


def audit(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["hand_scenario"] not in ("single-reach", "deep-reach", "shelf-reach"):
        raise ValueError("Expected single-hand study")
    observations = summary["observations"]
    viewer = HandView()
    streams = {"chest": [], "wrist": []}
    for seq, result in enumerate(observations, 1):
        stem = f"sample-{seq:03d}"
        with (
            np.load(folder / f"{stem}.npz") as sample,
            np.load(folder / "audit" / f"{stem}.npz") as gt,
        ):
            if not (
                seq == result["seq"] == int(sample["seq"])
                and result["tick"] == int(sample["tick"]) == int(gt["tick"])
            ):
                raise ValueError(f"Exposure mismatch at {stem}")
            if "ros_stamp_ns" in result and not np.all(
                sample["camera_stamps_ns"] == result["ros_stamp_ns"]
            ):
                raise ValueError(f"ROS mismatch at {stem}")
            _, _, _, boxes = viewer.update(sample, result, folder / f"{stem}-rgbd.npz")
            for rows, labels, detections in zip(
                streams.values(), gt["labels"], boxes, strict=True
            ):
                rows.append(dict(seq=seq, **score(labels, detections)))
    return {
        "run": folder.name,
        "scenario": summary["hand_scenario"],
        "physics_passed": summary["physics_passed"],
        "placed": summary["placement_completed"],
        "contacts": summary["human_contact_pairs"],
        "actions": Counter(x["action"] for x in observations),
        "native_timing": Counter(x["live_action"] for x in observations),
        **localization_counts(observations),
        "resumed": [x["seq"] for x in observations if x.get("resumed")],
        "cameras": {name: metrics(rows) for name, rows in streams.items()},
        "samples": streams,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
