"""Official EdgeTAM fixed-instance four-frame propagation probe; no re-prompts."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

root = Path("/trial")
out = root / "video"
out.mkdir(exist_ok=True)
frames = out / "frames"
frames.mkdir(exist_ok=True)
source = json.loads((root / "provenance.json").read_text())
paths = ["rgb-28.png", "rgb-29.png", "rgb-29-synthetic-hand.png", "rgb-29.png"]
metadata = []
for index, (name, original) in enumerate(
    zip(paths, [source[0], source[1], source[1], source[1]])
):
    image = cv2.imread(str(root / name))
    filename = frames / f"{index:05d}.jpg"
    cv2.imwrite(str(filename), image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    metadata.append(
        dict(
            **original,
            frame_index=index,
            synthetic=index == 2,
            replay=index == 3,
            predictor_input_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
            input_codec="JPEG100 derived from archived raw RGB",
            stamp_ns_eligible_for_temporal=index < 2,
        )
    )
(root / "video-provenance.json").write_text(json.dumps(metadata, indent=2))
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
predictor = build_sam2_video_predictor(
    "configs/edgetam.yaml",
    str(root / "edgetam.pt"),
    device="cuda",
    apply_postprocessing=False,
)
torch.cuda.synchronize()
loaded = time.perf_counter()
results = []
masks = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    state = predictor.init_state(str(frames), offload_video_to_cpu=True)
    torch.cuda.synchronize()
    initialized = time.perf_counter()
    predictor.add_new_points_or_box(
        state,
        frame_idx=0,
        obj_id=101,
        box=np.array([475, 0, 639, 188], np.float32),
        points=np.array([[516, 48], [505, 143]], np.float32),
        labels=np.ones(2, np.int32),
    )
    torch.cuda.synchronize()
    prompted = time.perf_counter()
    previous = prompted
    iterator = iter(predictor.propagate_in_video(state))
    while True:
        try:
            index, ids, logits = next(iterator)
        except StopIteration:
            break
        torch.cuda.synchronize()
        now = time.perf_counter()
        elapsed = (now - previous) * 1000
        mask = (logits[0, 0] > 0).cpu().numpy()
        masks.append(mask)
        entry = metadata[index]
        np.savez_compressed(
            out / f"mask-{index:02d}.npz",
            mask=mask,
            frame_index=index,
            track_id=101,
            stamp_ns=entry["stamp_ns"] if index < 2 else -1,
            source_stamp_ns=entry["stamp_ns"],
            seq=entry["seq"],
            tick=entry["tick"],
            q=np.asarray(entry["q"]),
            synthetic=entry["synthetic"],
            replay=entry["replay"],
            rgb_source_sha256=entry["rgb_sha256"],
            predictor_input_sha256=entry["predictor_input_sha256"],
        )
        cv2.imwrite(str(out / f"mask-{index:02d}.png"), mask.astype("u1") * 255)
        rgb = cv2.imread(str(frames / f"{index:05d}.jpg"))
        rgb[mask] = (rgb[mask] * 0.5 + np.array([70, 230, 50]) * 0.5).astype("u1")
        cv2.putText(
            rgb,
            f"Frame {index} ID {ids} - "
            + (
                "synthetic occlusion"
                if index == 2
                else "recovery replay"
                if index == 3
                else "archived RGB"
            ),
            (10, 22),
            0,
            0.55,
            (255, 255, 255),
            1,
        )
        cv2.imwrite(str(out / f"overlay-{index:02d}.png"), rgb)
        row = {
            "frame_index": index,
            "returned_ids": [int(i) for i in ids],
            "inference_ms": elapsed,
            "mask_pixels": int(mask.sum()),
        }
        if index == 2:
            hand = cv2.imread(str(root / "synthetic-hand-mask.png"), 0) > 0
            core = cv2.erode(hand.astype("u1"), np.ones((7, 7), "u1")) > 0
            boundary = hand & ~core
            row.update(
                occluder_pixels=int(hand.sum()),
                leak_pixels=int((mask & hand).sum()),
                core_pixels=int(core.sum()),
                core_leak_pixels=int((mask & core).sum()),
                boundary_pixels=int(boundary.sum()),
                boundary_leak_pixels=int((mask & boundary).sum()),
            )
        results.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.synchronize()
        previous = time.perf_counter()
recovery_iou = float((masks[1] & masks[3]).sum() / (masks[1] | masks[3]).sum())
report = {
    "source_commit": "7711e012a30a2402c4eaab637bdb00a521302c91",
    "checkpoint_sha256": "ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df",
    "model_load_ms": (loaded - start) * 1000,
    "init_state_ms": (initialized - loaded) * 1000,
    "first_prompt_ms": (prompted - initialized) * 1000,
    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    "returned_id_constant": all(r["returned_ids"] == [101] for r in results),
    "recovery_to_preocclusion_mask_iou": recovery_iou,
    "results": results,
    "limitations": [
        "Only4frames; not throughput benchmark.",
        "Returned ID is maintained predictor instance, not semantic identity recognition.",
        "Frame2synthetic and frame3replay must not be merged as fresh measured Temporal evidence; mask NPZ stamp=-1.",
        "Image/jpeg100 codec differs from source raw; allpixel coordinates retain original640x360 size.",
        "Synthetic hand has known injectedmask; no real-pouch groundtruth mask.",
        "Core is7x7 eroded hand; boundary is complementary3px shell.",
    ],
}
(root / "video-report.json").write_text(json.dumps(report, indent=2))
