"""Pinned official EdgeTAM prompt segmentation on archived Isaac chest images.
Prompt coordinates are experiment seeds, not object/hand classifier outputs.
The injected hand is a labeled synthetic occlusion, not a real human recording.
"""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

root = Path("/trial")
provenance = json.loads((root / "provenance.json").read_text())
weight_hash = hashlib.sha256()
with (root / "edgetam.pt").open("rb") as weight:
    for chunk in iter(lambda: weight.read(1048576), b""):
        weight_hash.update(chunk)
if (
    weight_hash.hexdigest()
    != "ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df"
):
    raise ValueError("Unexpected EdgeTAM checkpoint")
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
model = build_sam2(
    "configs/edgetam.yaml",
    str(root / "edgetam.pt"),
    device="cuda",
    apply_postprocessing=False,
)
torch.cuda.synchronize()
load_ms = (time.perf_counter() - started) * 1000
predictor = SAM2ImagePredictor(model)
images = [cv2.imread(str(root / f"rgb-{i}.png"))[:, :, ::-1].copy() for i in (28, 29)]
synthetic = images[-1].copy()
hand = np.zeros(synthetic.shape[:2], np.uint8)
# Palm and separately rounded fingers entering from the right.
cv2.ellipse(hand, (611, 118), (41, 26), -12, 0, 360, 255, -1)
for start, end, width in [
    ((598, 98), (530, 88), 14),
    ((600, 110), (522, 107), 14),
    ((603, 122), (532, 126), 13),
    ((606, 134), (548, 143), 12),
    ((625, 130), (607, 163), 16),
]:
    cv2.line(hand, start, end, 255, width, cv2.LINE_AA)
    cv2.circle(hand, end, width // 2, 255, -1)
hand = hand > 127
synthetic[hand] = np.array([196, 139, 102], np.uint8)
images.append(synthetic)
cv2.imwrite(str(root / "rgb-29-synthetic-hand.png"), synthetic[:, :, ::-1])
cv2.imwrite(str(root / "synthetic-hand-mask.png"), hand.astype("u1") * 255)
results = []
for index, (name, rgb) in enumerate(
    zip(("sample28", "sample29", "sample29_synthetic_hand"), images)
):
    if (
        index < 2
        and hashlib.sha256(rgb.tobytes()).hexdigest() != provenance[index]["rgb_sha256"]
    ):
        raise ValueError("RGB does not match exposure metadata")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(rgb)
        torch.cuda.synchronize()
        encoded = time.perf_counter()
        masks, scores, logits = predictor.predict(
            box=np.array([475, 0, 639, 188], np.float32),
            point_coords=np.array([[516, 48], [505, 143]], np.float32),
            point_labels=np.array([1, 1]),
            multimask_output=True,
        )
    torch.cuda.synchronize()
    done = time.perf_counter()
    best = int(np.argmax(scores))
    mask = masks[best].astype(bool)
    if index < 2:
        meta = provenance[index]
        np.savez_compressed(
            root / f"single-mask-{meta['seq']:03d}.npz",
            mask=mask,
            stamp_ns=meta["stamp_ns"],
            seq=meta["seq"],
            tick=meta["tick"],
            q=meta["q"],
            rgb_source_sha256=meta["rgb_sha256"],
            source_npz_sha256=meta["source_npz_sha256"],
            mask_kind="official_edgeTAM_image_prediction",
            seed_kind="manual_box_plus_two_print_points",
        )
    cv2.imwrite(str(root / f"{name}-mask.png"), mask.astype("u1") * 255)
    overlay = rgb.copy()
    overlay[mask] = (overlay[mask] * 0.5 + np.array([50, 230, 70]) * 0.5).astype("u1")
    cv2.rectangle(overlay, (475, 0), (639, 188), (255, 205, 0), 1)
    if name.endswith("hand"):
        contours, _ = cv2.findContours(
            hand.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 0, 255), 1)
    cv2.putText(
        overlay,
        name,
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(root / f"{name}-overlay.png"), overlay[:, :, ::-1])
    row = {
        "name": name,
        "set_image_ms": (encoded - start) * 1000,
        "decode_ms": (done - encoded) * 1000,
        "total_ms": (done - start) * 1000,
        "mask_pixels": int(mask.sum()),
        "predicted_iou": float(scores[best]),
        "candidate_scores": [float(v) for v in scores],
    }
    if name.endswith("hand"):
        row["injected_occluder_pixels"] = int(hand.sum())
        row["occluder_pixels_in_payload_mask"] = int((hand & mask).sum())
        row["occluder_leak_fraction"] = float((hand & mask).sum() / hand.sum())
    results.append(row)
    print(json.dumps(row), flush=True)
report = {
    "source_commit": "7711e012a30a2402c4eaab637bdb00a521302c91",
    "checkpoint_sha256": "ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df",
    "torch": torch.__version__,
    "device": torch.cuda.get_device_name(),
    "precision": "bf16",
    "load_ms": load_ms,
    "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    "model_params": sum(p.numel() for p in model.parameters()),
    "prompt": {
        "box": [475, 0, 639, 188],
        "positive_points": [[516, 48], [505, 143]],
        "source": "manual experiment seed based on visible held-pouch projection; no semantic classifier",
    },
    "results": results,
    "limitations": [
        "No ground-truth bag segmentation; predicted_iou is a model confidence, not measured accuracy.",
        "Synthetic flat-color hand is only an occlusion stress test, not proof of real hand separation.",
        "No ROS control integration or motion/relationship classification.",
        "Single-image predictions, not video propagation or end-to-end control latency.",
        "CUDA mask-hole postprocessing disabled (optional extension unavailable).",
    ],
}
(root / "report.json").write_text(json.dumps(report, indent=2))
