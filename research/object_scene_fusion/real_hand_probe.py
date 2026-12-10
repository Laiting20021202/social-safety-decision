"""Fixed, source-bound real-hand frame probe; existing CPU detectors, no hardware."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

repo = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument(
    "--archive",
    type=Path,
    help="Relocated original recording; RGB hashes must still match",
)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
baseline = json.loads(
    (repo / "results/object_scene_fusion/real-hand-probe.json").read_text()
)
protocol = json.loads(
    (repo / "results/object_scene_fusion/real-hand-search-probe.json").read_text()
)["protocol"]
(out / "protocol.json").write_text(json.dumps(protocol, indent=2))
manifest = repo / "results/object_scene_fusion/real-hand-cases.json"

assert hashlib.sha256(manifest.read_bytes()).hexdigest() == protocol["manifest_sha256"]
for name, digest in protocol["code_sha256"].items():
    assert hashlib.sha256((repo / name).read_bytes()).hexdigest() == digest, name
sys.path[:0] = [
    str(repo / "src/realtime_3d_safety_decision"),
    str(repo / "hardware/retail_grasp"),
    str(repo / "hardware/retail_grasp/single"),
]
from realtime_safety.edgetam_tracker.hand_semantic_gate import (
    MediaPipeHandDetector,
    MediaPipeHandDetectorConfig,
)
from sim3d.interaction import HandDetector

cases = json.loads(manifest.read_text())
source = args.archive or Path(cases["source"])
cv2.setNumThreads(1)
import mediapipe

if mediapipe.__version__ != protocol["mediapipe_version"]:
    raise ValueError("MediaPipe version differs from fixed trial")
inputs = []
for row in cases["frames"]:
    path = source / row["left_rgb"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["left_rgb_sha256"]
    inputs.append(
        {
            "frame": row["frame"],
            "camera": "left",
            "label": row["label"],
            "path": path,
            "stamp_ns": row["left_stamp_ns"],
            "rgb_sha256": row["left_rgb_sha256"],
        }
    )
for frame in protocol["blind_chest_frames"]:
    row = next(r for r in cases["frames"] if r["frame"] == frame)
    path = source / f"chest/rgb/{frame:06d}.jpg"
    expected = next(
        r["rgb_sha256"]
        for r in baseline["results"]["frames"]
        if r["camera"] == "chest" and r["frame"] == frame
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    inputs.append(
        {
            "frame": frame,
            "camera": "chest",
            "label": "contact_intervention_outside_chest_view",
            "path": path,
            "stamp_ns": row["chest_stamp_ns"],
            "rgb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
results = []
load_times = {}
for profile in ("zero_degree", "existing_augmented_crop", "all_crops_union"):
    folder = out / profile
    folder.mkdir(exist_ok=True)
    (folder / "misses").mkdir(exist_ok=True)
    records = []
    start = time.perf_counter()
    if profile == "zero_degree":
        options = {
            k: v for k, v in protocol["profiles"][profile].items() if k != "class"
        }
        options["rotation_augmentation_degrees"] = tuple(
            options["rotation_augmentation_degrees"]
        )
        detector = MediaPipeHandDetector(MediaPipeHandDetectorConfig(**options))
        detector.load()
    else:
        detector = HandDetector(crop=True, search_all=profile == "all_crops_union")
        inner = detector.detector.infer_rgb

        def capture(rgb, infer=inner, sink=records):
            detected = infer(rgb)
            sink.append(detected)
            return detected

        detector.detector.infer_rgb = capture
    load_times[profile] = (time.perf_counter() - start) * 1000
    try:
        for item in inputs:
            bgr = cv2.imread(str(item["path"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            records.clear()
            start = time.perf_counter()
            if profile == "zero_degree":
                detected = detector.infer_rgb(rgb)
                boxes = [d.bbox_xyxy.tolist() for d in detected]
                confidence = [d.confidence for d in detected]
                classes = [d.class_name for d in detected]
                calls = 1
            else:
                boxes, _ = detector.detect(rgb)
                selected = (
                    [v for r in records for v in r]
                    if profile == "all_crops_union"
                    else next((r for r in reversed(records) if r), [])
                )
                confidence = [d.confidence for d in selected]
                classes = [d.class_name for d in selected]
                calls = len(records)
                assert len(boxes) == len(confidence)
            latency = (time.perf_counter() - start) * 1000
            row = {
                **item,
                "path": str(item["path"]),
                "profile": profile,
                "latency_ms": latency,
                "inference_calls": calls,
                "detections": [
                    {"box": box, "handedness_confidence": float(c), "class_name": cl}
                    for box, c, cl in zip(boxes, confidence, classes)
                ],
            }
            row["any_hand_detected"] = bool(boxes)
            row["approx_contact_region_overlaps"] = []
            if item["camera"] == "left":
                for region in protocol["contact_regions"].get(str(item["frame"]), []):
                    b = np.array(region["box"], float)
                    area = np.prod(b[2:] - b[:2])
                    overlaps = []
                    for index, box in enumerate(boxes):
                        a = np.array(box, float)
                        inter = float(
                            np.prod(
                                np.maximum(
                                    0,
                                    np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]),
                                )
                            )
                        )
                        iou = inter / (float(np.prod(a[2:] - a[:2])) + area - inter)
                        overlaps.append(
                            {
                                "detection": index,
                                "region_coverage": float(inter / area),
                                "iou": float(iou),
                            }
                        )
                    hit = any(
                        v["region_coverage"] >= 0.30 and v["iou"] >= 0.10
                        for v in overlaps
                    )
                    row["approx_contact_region_overlaps"].append(
                        dict(**region, coverage_gate=hit, detections=overlaps)
                    )
            preview = bgr.copy()
            for i, (box, conf, cl) in enumerate(zip(boxes, confidence, classes)):
                x, y, X, Y = np.rint(box).astype(int)
                cv2.rectangle(preview, (x, y), (X, Y), (40, 220, 40), 2)
                cv2.putText(
                    preview,
                    f"{i} {cl} H:{conf:.2f}",
                    (x, max(12, y - 5)),
                    0,
                    0.4,
                    (30, 200, 30),
                    1,
                )
            if item["camera"] == "left":
                for region in protocol["contact_regions"].get(str(item["frame"]), []):
                    x, y, X, Y = region["box"]
                    cv2.rectangle(preview, (x, y), (X, Y), (230, 40, 230), 1)
                    cv2.putText(
                        preview,
                        region["id"],
                        (x, min(354, Y + 12)),
                        0,
                        0.32,
                        (230, 40, 230),
                        1,
                    )
            cv2.putText(
                preview,
                f"{profile} {item['camera']} {item['frame']} | {latency:.1f} ms",
                (7, 17),
                0,
                0.42,
                (255, 255, 255),
                1,
            )
            name = f"{item['camera']}-{item['frame']:06d}"
            cv2.imwrite(str(folder / f"{name}-overlay.png"), preview)
            positive = item["camera"] == "left" and item["label"] != "no_visible_hand"
            contact_miss = any(
                r["id"].startswith("contact_") and not r["coverage_gate"]
                for r in row["approx_contact_region_overlaps"]
            )
            if positive and (not boxes or contact_miss):
                shutil.copy2(item["path"], folder / "misses" / f"{name}.jpg")
            results.append(row)
            print(json.dumps(row), flush=True)
    finally:
        detector.close()
summary = {}
for profile in ("zero_degree", "existing_augmented_crop", "all_crops_union"):
    rows = [r for r in results if r["profile"] == profile and r["camera"] == "left"]
    positive = [r for r in rows if r["label"] != "no_visible_hand"]
    negative = [r for r in rows if r["label"] == "no_visible_hand"]
    lat = [r["latency_ms"] for r in rows]
    summary[profile] = {
        "positive_images": len(positive),
        "positive_images_with_any_detected_hand": sum(
            r["any_hand_detected"] for r in positive
        ),
        "no_visible_hand_images": len(negative),
        "no_visible_hand_images_with_detection": sum(
            r["any_hand_detected"] for r in negative
        ),
        "latency_median_ms": float(np.median(lat)),
        "latency_p90_ms": float(np.quantile(lat, 0.9)),
        "latency_first_frame_ms": lat[0],
        "blind_chest": [
            {"frame": r["frame"], "detections": len(r["detections"])}
            for r in results
            if r["profile"] == profile and r["camera"] == "chest"
        ],
        "contact_region_flags": {
            str(r["frame"]): {
                k["id"]: k["coverage_gate"] for k in r["approx_contact_region_overlaps"]
            }
            for r in positive
            if r["approx_contact_region_overlaps"]
        },
    }
(out / "results.json").write_text(
    json.dumps(
        {
            "protocol_sha256": hashlib.sha256(
                (out / "protocol.json").read_bytes()
            ).hexdigest(),
            "initialization_ms": load_times,
            "summary": summary,
            "frames": results,
        },
        indent=2,
    )
)
print("SUMMARY", json.dumps(summary), flush=True)
