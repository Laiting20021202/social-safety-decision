"""Offline frozen-model ablations. Requires no ROS graph, network, or robot."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import patch
import time

import cv2
import numpy as np
from PIL import Image
import torch

import live
import volume
from joint import COLUMNS, projection_grid
from rectify import K, maps
from sim3d import temporal_pair as tp
from sim3d.hand_rays import RGBHandRays
from sim3d.hand_voxels import make_head, localize, SCENE_START

MODES = {
    "off": (False, False),
    "on": (True, True),
    "geometry": (True, False),
    "features": (False, True),
}
HAND_SHA = "d90a218cabf525dab8f2e1efc09fed42b06d79af3a4a74e2887d866e42076ff9"


def verify():
    assets = {
        Path(os.environ["MAST3R_WEIGHTS"]): tp.BACKBONE_SHA,
        Path(os.environ["OPENARM_RECON_RESULTS"]) / "mast3r_joint_rgb.pt": tp.HEAD_SHA,
        Path(os.environ["OPENARM_LINK_SAMPLES"]): tp.CAD_SHA,
        Path(os.environ["OPENARM_RIG_FILE"]): tp.RIG_SHA,
        Path(os.environ["HAND_WEIGHTS"]): HAND_SHA,
    }
    assets.update({Path(live.__file__).with_name(k): v for k, v in tp.SOURCE_SHAS.items()})
    for path, expected in assets.items():
        assert tp._sha(path) == expected, path
    return {path.name: val for path, val in assets.items()}


def load():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = live.CameraReconstructor("rgb", Path(os.environ["MAST3R_WEIGHTS"]))
    model.net.requires_grad_(False)
    tp._fuse_attention(model.backbone)
    check = torch.load(os.environ["HAND_WEIGHTS"], map_location="cpu", weights_only=True)
    assert check["scene_head_sha256"] == tp.HEAD_SHA
    head = make_head().cuda().eval().requires_grad_(False)
    head.load_state_dict(check["state"])
    rays = RGBHandRays(check["rgb_presence"], check["rgb_ray_depth"], "cuda")
    return model, head, check["threshold"], rays


def protect(memory, state, prior, occupied):
    # Match the live worker's exclusion of hand observations from the static map.
    local = occupied - SCENE_START
    local = local[np.all((local >= 0) & (local < tp.SHAPE), axis=1)]
    if len(local):
        mask = np.zeros(tp.SHAPE, bool)
        mask[tuple(local.T)] = True
        memory[:, mask.ravel()] = 0 if prior[0] is None else prior[0][:, mask.ravel()]
        mask_gpu = torch.as_tensor(mask, device=state.device)
        state = (
            state.masked_fill(mask_gpu, 0)
            if prior[1] is None
            else torch.where(mask_gpu, prior[1], state)
        )
    return memory, state


def rgb_inputs(folder, frame):
    images, views, coords = [], [], []
    for i in range(2):
        jpeg = (folder / f"{frame['t']}-{i}.jpg").read_bytes()
        assert hashlib.sha256(jpeg).hexdigest() == frame["sha"][i]
        mx, my = maps(tuple(frame["K"][i]), (), "")
        im = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        images.append(cv2.remap(im, mx, my, cv2.INTER_LINEAR))
        coords.append(np.stack([mx[::4, ::4], my[::4, ::4]], axis=-1))
        views.append(
            dict(
                K=np.reshape(frame["K"][i], (3, 3)),
                jpeg=jpeg,
                base_from_optical=np.array(frame["T"][i]),
            )
        )
    return np.stack(images), views, np.stack(coords)


def observation(model, rgb, views, coords, q, boxes, rays):
    # grasp_cloud.regions logs 320x180 proposals but sends 640x360 rectangles.
    boxes = [[[2 * x for x in box] for box in eye] for eye in boxes]
    T = np.stack([v["base_from_optical"] for v in views])
    Ks = np.stack([K, K])
    points = model.cad.points(tp.JOINT_NAMES, q)
    with tp.capture_dpt(model, descriptors=False) as dense:
        embedding, frozen = model.rgb_features(rgb)
    # One shared backbone, then independent memory updates and decoder passes.
    # Capture exactly the unquantized argument used by the pinned implementation.
    with patch.object(volume, "update_memory", wraps=volume.update_memory) as update:
        geo, _, weights = volume.observation(rgb, None, frozen, Ks, T, points, None, True)
        current = update.call_args.args[0]
    uv = torch.from_numpy(projection_grid(Ks[None], T[None])).cuda()[None]
    wt = torch.from_numpy(np.rint(weights * 255).astype(np.uint8)).cuda()[None, None]
    hand = None
    if any(boxes):
        scale = volume.metric_scale(frozen["raw"][1], frozen["raw_conf"][1], K, T)
        xyz = np.stack([dense[i]["xyz"] for i in (1, 2)]) * scale
        inputs = dict(
            pointmap_base=(xyz @ T[0, :3, :3].T + T[0, :3, 3]).astype("f4"),
            point_confidence=np.stack([dense[i]["conf"] for i in (1, 2)]).astype("f2"),
            image_uv=coords.astype("f4"),
        )
        hand, boxes = rays.evidence(inputs, views, boxes)
    return embedding, geo, wt, uv, hand, boxes, current


@torch.inference_mode()
def trial(source, dest, models, limit=None):
    model, head, threshold, rays = models
    data = json.loads((source / "inputs.json").read_text())
    frames = data["frames"][:limit]
    assert all(a["t"] < b["t"] for a, b in zip(frames, frames[1:]))
    model.reset()
    memory = {key: (None, None) for key in MODES}
    records, archive = [], {}
    hook_values = []
    hook = model.net.head.output[-1].register_forward_pre_hook(
        lambda _, args: hook_values.append(args[0][0].half().cpu().numpy())
    )
    try:
        for index, frame in enumerate(frames):
            rgb, views, coords = rgb_inputs(source, frame)
            emb, geo, wt, uv, hand, boxes, current = observation(
                model, rgb, views, coords, frame["q"], frame["boxes"], rays
            )
            row = {"t": frame["t"], "warm": frame["warm"]}
            arrays = {"surface": geo[0], "free": geo[1]}
            for name, (use_geo, use_features) in MODES.items():
                prev = memory[name]
                gmem = prev[0] if use_geo else None
                initial = prev[1] if use_features else None
                gm = volume.update_memory(current, gmem)
                packed = geo.copy()
                packed[15:] = (
                    (np.clip(gm, 0, 1) * 255).round().astype(np.uint8).reshape(4, *tp.SHAPE)
                )
                assert np.array_equal(geo[:15], packed[:15])
                if not use_geo:
                    assert np.array_equal(geo, packed)
                input_geo = torch.from_numpy(packed[COLUMNS]).cuda()[None, None]
                hook_values.clear()
                logits, state = model.net.decode(emb, input_geo, wt, uv, initial=initial)
                probs = logits[0, 0].float().softmax(0).cpu().numpy()
                assert np.isfinite(probs).all()
                arrays[name + "_class"] = probs.argmax(0).astype("u1")
                arrays[name + "_pouch"] = np.rint(255 * probs[2]).astype("u1")
                arrays[name + "_mem"] = packed[15]
                if hand is not None:
                    obs, occ = localize(
                        head, threshold, dict(hand, decoder=hook_values[0]), views, boxes
                    )
                else:
                    obs, occ = {"boxes_m": []}, np.empty((0, 3), dtype=int)
                row[name] = dict(
                    boxes=obs["boxes_m"],
                    count=len(occ),
                    cells=occ.tolist(),
                    unresolved=obs.get("unresolved", [[], []]),
                )
                if use_geo or use_features:
                    memory[name] = protect(gm, state, prev, occ)
            if not index:
                for name in MODES:
                    assert row[name] == row["off"]
                    for suffix in ("_class", "_mem", "_pouch"):
                        assert np.array_equal(arrays[name + suffix], arrays["off" + suffix])
            records.append(row)
            for key, value in arrays.items():
                archive.setdefault(key, []).append(value)
    finally:
        hook.remove()
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "outputs.npz", **{k: np.stack(v) for k, v in archive.items()})
    temp = dest / "record.tmp"
    temp.write_text(json.dumps(records))
    temp.replace(dest / "record.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = args.base / (f"smoke-{args.limit}" if args.limit else "predictions")
    out.mkdir(exist_ok=True)
    assets = verify()
    (out / "versions.json").write_text(
        json.dumps(
            dict(
                assets=assets,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                numpy=np.__version__,
                runtime=tp.provenance(HAND_SHA),
            ),
            indent=2,
        )
    )
    models = load()
    for folder in sorted((args.base / "inputs").glob("[0-9]*")):
        if args.only and int(folder.name) not in args.only:
            continue
        dest = out / folder.name
        if (dest / "record.json").exists():
            continue
        start = time.monotonic()
        trial(folder, dest, models, args.limit)
        print(folder.name, "finished", round(time.monotonic() - start, 2), flush=True)
