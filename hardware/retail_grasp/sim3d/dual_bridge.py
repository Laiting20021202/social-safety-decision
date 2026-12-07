"""Experimental dual-camera RGB reconstruction/ownership relay, no actuator IO.

This entry deliberately refuses sparse-only clearance. Its decision JSON is
consumed by the same simulation gate as the existing metric controller; all
input frames, metric matches and semantic masks are retained for replay.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]
from active.metric import SelfFilter
from active.temporal_control import evaluate
from active.worker import grasp_transform
from sim3d.bridge import jpeg, observer_paths, planner, wait
from sim3d.dual_world import DualWorld
from sim3d.semantic import SemanticPair
from sim3d.stereo import StereoPair
from sim3d.temporal_pair import TemporalError, TemporalPair
from taught import load_route


def observation_now(sample, stamp_ns, received_ns, *, clock=time.monotonic_ns):
    """Charge real inference/queue/planning time even when Isaac is paused."""
    exposed = int(sample.get("exposure_monotonic_ns", received_ns))
    current = clock()
    if exposed <= 0 or exposed > received_ns or current < received_ns:
        raise ValueError("Invalid exposure monotonic clock")
    return stamp_ns + current - exposed


def frames(sample):
    records = []
    for i, name in enumerate(("chest", "wrist")):
        packet = jpeg(sample["rgb" if name == "chest" else "wrist_rgb"]).tobytes()
        records.append(
            {
                "camera_id": name,
                "stamp_ns": int(sample["camera_stamps_ns"][i]),
                "rgb_sha256": hashlib.sha256(packet).hexdigest(),
                "jpeg": packet,
                "K": sample[f"{name}_K"],
                "base_from_optical": sample[f"{name}_pose"],
            }
        )
    return records


def run(folder):
    if not wait(folder / "anchor.npz"):
        return
    capture = hashlib.sha256((folder / "anchor.npz").read_bytes()).hexdigest()
    model = folder / "model"
    req = json.loads((model / "request.json").read_text())
    req["overlay_capture_sha256"] = req["capture_sha256"]
    req["capture_sha256"] = capture
    (model / "request.json").write_text(json.dumps(req))
    robot = SelfFilter.load(
        (model / "native.urdf").read_text(), os.environ["OPENARM_DESCRIPTION_ROOT"]
    )
    with np.load(folder / "anchor.npz") as ref:
        world = DualWorld(dict(ref), robot)
        world.register_static(ref["q"], [[0.10, -0.295, 0.175], [0.29, 0.035, 0.47]])
    with (
        planner(model) as request,
        planner(model) as observer,
        StereoPair() as stereo,
        SemanticPair() as semantic,
        TemporalPair() as temporal,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        observer_paths(folder, observer)
        seq = 0
        while True:
            seq += 1
            stem = f"sample-{seq:03d}"
            if not wait(folder / (stem + ".npz")):
                return
            with np.load(folder / (stem + ".npz")) as source:
                sample = dict(source)
            begin = time.monotonic()
            received_ns = time.monotonic_ns()
            world.set_objects(
                json.loads(str(sample.get("world_objects_json", "[]"))),
                int(sample["tick"]),
            )
            views = frames(sample)
            geom = pool.submit(stereo.infer, views)
            hand = pool.submit(semantic.infer, views)
            memory = pool.submit(temporal.infer, views, sample["q"])
            match, semantics = geom.result(), hand.result()
            try:
                decoded = memory.result()
            except TemporalError as exc:
                decoded = {"processed": False, "failure": str(exc)}
            if decoded["processed"]:
                np.savez_compressed(
                    folder / (stem + "-temporal.npz"),
                    **{
                        k: decoded[k]
                        for k in (
                            "geometry",
                            "classes",
                            "probability",
                            "evidence",
                            "K",
                            "T",
                        )
                    },
                )
            # Save numeric evidence separately; the controller receives no audit
            # depth, simulated object identities or challenge timing.
            if bool(sample.get("observer_request", False)):
                observer_paths(folder, observer, sample)
            q, path = sample["q"], sample["path"]
            measured = np.c_[np.tile(q[:7], (len(path), 1)), path]
            loaded = bool(sample["loaded"])
            bag = grasp_transform(load_route()["packets"][0])
            if loaded and np.asarray(sample.get("held_transform", [])).shape == (4, 4):
                bag = sample["held_transform"]
            try:
                if not match["processed"]:
                    raise ValueError(f"Stereo inference failed: {match['failure']}")
                from sim3d.temporal_fusion import validate

                validate(decoded, views, q)
                scene, points, _foreign = world.update(
                    match,
                    semantics,
                    views,
                    q,
                    held=bag if loaded else None,
                    temporal=decoded,
                )
                point_labels = world.point_labels
            except ValueError as exc:
                # A temporary overlap/segmentation failure is a HOLD sample,
                # not a process exit that kills the next active-view attempt.
                scene = world.unavailable(min(v["stamp_ns"] for v in views), str(exc))
                points = match["xyz_base"] if match["processed"] else np.empty((0, 3))
                point_labels = np.full(len(points), 4, np.uint8)
            pixels = match["pixel_uv"] if match["processed"] else np.empty((2, 0, 2))
            uv = np.rint(pixels[0]).astype(int)
            color = sample["rgb"][uv[:, 1], uv[:, 0]].copy()
            color[point_labels == 3] = [255, 90, 20]
            color[point_labels == 6] = [70, 170, 255]
            shown = ~np.isin(point_labels, [1, 2, 5])
            np.savez_compressed(
                folder / (stem + "-dual.npz"),
                xyz_base=points,
                pixel_uv=pixels,
                rgb=color,
                labels=point_labels,
                shown=shown,
                # Failure remains an explicit flag; no object/None arrays.
                semantic_processed=[v["processed"] for v in semantics["views"]],
                chest_hand=semantics["views"][0]["human_mask"]
                if semantics["views"][0]["processed"]
                else np.zeros((360, 640), bool),
                wrist_hand=semantics["views"][1]["human_mask"]
                if semantics["views"][1]["processed"]
                else np.zeros((360, 640), bool),
            )
            scene["capture_sha256"] = capture
            (folder / f"world-{seq:03d}.json").write_text(json.dumps(scene))
            try:
                result = evaluate(
                    request,
                    scene,
                    capture,
                    observation_now(sample, scene["stamp_ns"], received_ns),
                    q[:15],
                    measured,
                    loaded=loaded,
                )
                age_ns = (
                    observation_now(sample, scene["stamp_ns"], received_ns)
                    - scene["stamp_ns"]
                )
                if result["action"] != "hold" and age_ns > 450_000_000:
                    result = {
                        "action": "hold",
                        "reason": "Dual observation expired during planning",
                    }
            except ValueError as exc:
                result = {
                    "action": "hold",
                    "reason": scene.get("measurement_failure", str(exc)),
                }
            result.update(
                seq=seq,
                tick=int(sample["tick"]),
                loaded=loaded,
                response_ms=round((time.monotonic() - begin) * 1000, 2),
                observation_age_ms=round(
                    (
                        observation_now(sample, scene["stamp_ns"], received_ns)
                        - scene["stamp_ns"]
                    )
                    / 1e6,
                    2,
                ),
                age_source="exposure_monotonic"
                if "exposure_monotonic_ns" in sample
                else "receive_lower_bound",
                geometry_ms=match.get("latency_ms", match.get("elapsed_ms")),
                semantic_hand_pixels={
                    v["camera_id"]: int(v["hand_mask"].sum())
                    if v["processed"]
                    else None
                    for v in semantics["views"]
                },
                semantic_human_pixels={
                    v["camera_id"]: int(v["human_mask"].sum())
                    if v["processed"]
                    else None
                    for v in semantics["views"]
                },
                boxes=len(scene["boxes_mm"]),
                fixed_count=scene["fixed_count"],
                self_points=scene["self_points"],
                payload_points=scene["payload_points"],
                human_points=scene["human_points"],
                occluded_points=scene["occluded_points"],
                known_object_points=scene["known_object_points"],
                known_object_count=scene["known_object_count"],
                matched_points=len(points),
                camera_sources=[
                    {k: v[k] for k in ("camera_id", "stamp_ns", "rgb_sha256")}
                    for v in views
                ],
                stereo_worker_sources=match["views"],
                temporal_decoder={
                    k: decoded.get(k)
                    for k in (
                        "processed",
                        "failure",
                        "views",
                        "q_sha256",
                        "sequence",
                        "model",
                        "metric_scale",
                        "elapsed_ms",
                        "clearance_claim",
                    )
                },
                temporal_fusion=scene.get("temporal_decoder"),
                geometry_processed=match["processed"],
                semantic_processed={
                    v["camera_id"]: v["processed"] for v in semantics["views"]
                },
            )
            temp = folder / (stem + ".tmp")
            temp.write_text(json.dumps(result, allow_nan=False))
            temp.rename(temp.with_suffix(".json"))
            print("DUAL_CONTROL", json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    try:
        run(args.out)
    except Exception:
        (args.out / "error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
