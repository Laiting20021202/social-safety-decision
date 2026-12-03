"""Offline secondary hand-landmark passes on the pre-labelled 36 D415 image pairs.

The private index contains image-level presence labels and already scored baseline
outputs. No recording, image, mask or per-frame identity is written to the report.
Only use this audit to evaluate missed hands and nuisance stops.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def counts(truth_and_detect):
    rows = [(truth,pred) for truth,pred in truth_and_detect if truth is not None]
    return dict(tp=sum(bool(a and b) for a,b in rows), fn=sum(bool(a and not b) for a,b in rows),
                fp=sum(bool(not a and b) for a,b in rows), tn=sum(bool(not a and not b) for a,b in rows))


def pair_rows(records, key):
    pairs = {}
    for r in records:
        pairs.setdefault((r["episode"],r["frame"]),[]).append(r)
    for records in pairs.values():
        label = (True if any(r["label"] is True for r in records) else
                 None if any(r["label"] is None for r in records) else False)
        yield label, any(r[key] for r in records)


def run(args):
    import mediapipe
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/realtime_3d_safety_decision"))
    from realtime_safety.edgetam_tracker.hand_semantic_gate import MediaPipeHandDetector, MediaPipeHandDetectorConfig
    cfg=dict(static_image_mode=True, maximum_hands=4, minimum_detection_confidence=.5,
             temporal_hold_frames=0, model_complexity=1)
    rotated=MediaPipeHandDetector(MediaPipeHandDetectorConfig(**cfg, rotation_augmentation_degrees=(0,90,-90,180)))
    crop=MediaPipeHandDetector(MediaPipeHandDetectorConfig(**cfg))
    rotated.load()
    crop.load()
    index=json.loads(args.baseline.read_text())
    records=index["rows"]
    elapsed=[]
    try:
        for name in sorted(set(r["episode"] for r in records)):
            folder=args.demos/name
            frames=[json.loads(t) for t in (folder/"frames.jsonl").read_text().splitlines()]
            for r in (r for r in records if r["episode"]==name):
                raw=cv2.imread(str(folder/frames[r["frame"]]["views"][r["camera"]]["rgb"]))
                if raw is None:
                    raise ValueError("Missing archived RGB frame")
                rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
                start=time.perf_counter()
                whole=bool(rotated.infer_rgb(rgb))
                # Fixed overlapping windows, identical for both views and every sample.
                h,w=rgb.shape[:2]
                tile_w,tile_h=round(2*w/3),round(3*h/4)
                boxes=[(x,y) for y in (0,h-tile_h) for x in (0,w-tile_w)]
                regional=False
                for x,y in boxes:
                    roi=np.ascontiguousarray(rgb[y:y+tile_h,x:x+tile_w])
                    regional=bool(crop.infer_rgb(roi)) or regional
                elapsed.append(time.perf_counter()-start)
                r.update(rotate=whole, regional=regional, either=whole or regional,
                         base_rotate=r["temporal_detection"] or whole,
                         base_region=r["temporal_detection"] or regional,
                         base_either=r["temporal_detection"] or whole or regional)
    finally:
        rotated.close()
        crop.close()
    metrics={}
    keys=("temporal_detection","rotate","regional","either","base_rotate","base_region","base_either")
    for name,rows in (("all_reviewed",records),
                      ("fourth_policy_holdout", [r for r in records if r["episode"]==args.holdout])):
        metrics[name]={k:dict(images=counts((r["label"],r[k]) for r in rows),
                              either_view_pair=counts(pair_rows(rows,k))) for k in keys}
    result=dict(purpose="Retrospective diagnostic on the same prelabelled real pairs where the baseline misses were identified. No deployment changes.",
                source_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),version=mediapipe.__version__,
                configuration=cfg, methods=dict(rotate="full image at 0, +90, -90 and 180 degrees",
                  regional="four fixed overlapping 2/3-width by 3/4-height tiles, unrotated", base="archived temporal/flow baseline"),
                depth="secondary detections are image-presence only, without depth or base-frame certification",
                seconds_per_two_secondary_methods_per_view_p50=float(np.median(elapsed)),metrics=metrics)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics["all_reviewed"]["base_either"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","demos","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--holdout",required=True)
    cv2.setNumThreads(1)
    run(p.parse_args())
