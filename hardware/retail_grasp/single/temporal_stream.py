"""Online pointmaps and temporal labels. One t0 anchor, then stamped chest JPEGs."""

import base64
import json
import struct
import sys
import time
import zlib

import cv2
import numpy as np
import torch
from live import COLUMNS, observation, projection_grid
from rectify import K, maps, rectify


def rgb_rectify(image, args):
    k, d, model = args
    mx, my = maps(tuple(np.ravel(k)), tuple(d), model)
    return cv2.remap(image[:, :, ::-1], mx, my, cv2.INTER_LINEAR)


def encode(array):
    return base64.b64encode(zlib.compress(array.tobytes(), 1)).decode()


def stream(model, current, previous, depth, pose, args, shape, *, init_only=False):
    # The thin chest model supplies the temporal decoder. Ask its frozen
    # MASt3R branch for raw pointmaps as well as embeddings. The two views
    # are consecutive exposures of ONE fixed camera, not a stereo pair.
    model.mode = "rgb"
    ks, poses = np.stack([K, K]), np.stack([pose, pose])
    uv = torch.from_numpy(projection_grid(ks[None], poses[None])).cuda()[None]
    empty = np.empty((0, 3), "f4")
    zero = np.zeros(shape, "f4")

    def infer(rgb, anchor=None):
        tokens, frozen = model.rgb_features(rgb)
        z = frozen["raw"][0, :, :, 2]
        conf = frozen["raw_conf"][0]
        valid = np.isfinite(z) & (z > 0) & np.isfinite(conf) & (conf > 1)
        if anchor is None and depth is None:
            if valid.sum() < 200:
                raise ValueError("Too little RGB pointmap support")
            # One fixed display normalization for the whole stream. No metric
            # reference is emitted, so this can never initialize World.
            anchor = 0.45 / float(np.median(z[valid]))
            print(
                "TEMPORAL_ANCHOR",
                json.dumps({"relative": True, "display_scale": anchor}),
                flush=True,
            )
        if anchor is None:
            measured = depth[::2, ::2]
            idx = valid & (measured > 0.16) & (measured < 1.5)
            if idx.sum() < 200:
                raise ValueError("too few t0 scale correspondences")
            anchor = float(np.median(measured[idx] / z[idx]))
            if not np.isfinite(anchor) or anchor <= 0:
                raise ValueError("invalid t0 pointmap scale")
            err = np.abs(measured[idx] - anchor * z[idx])
            print(
                "TEMPORAL_ANCHOR",
                json.dumps(
                    {
                        "scale": anchor,
                        "samples": int(idx.sum()),
                        "median_residual_m": float(np.median(err)),
                        "p90_residual_m": float(np.quantile(err, 0.90)),
                    }
                ),
                flush=True,
            )
            optical = depth
        else:
            metric = z * anchor
            valid &= (metric > 0.16) & (metric < 1.5)
            optical = cv2.resize(
                np.where(valid, metric, 0), (320, 240), interpolation=cv2.INTER_NEAREST
            )
        # Reuse the pinned runtime's temporal update, explicitly supplying
        # the pointmap-derived optical Z after t0. No depth stream exists.
        geo, model.geometry_memory, weights = observation(
            rgb,
            np.stack([optical, np.zeros_like(optical)]),
            frozen,
            ks,
            poses,
            empty,
            model.geometry_memory,
            True,
        )
        geo_t = torch.from_numpy(geo[COLUMNS]).cuda()[None, None]
        wt = torch.from_numpy(np.rint(weights * 255).astype("u1")).cuda()[None, None]
        logits, model.learned_memory = model.net.decode(
            tokens, geo_t, wt, uv, initial=model.learned_memory
        )
        scores = logits[0, 0].float()
        if not torch.isfinite(scores).all().item():
            raise ValueError("invalid temporal scores")
        return (
            anchor,
            scores.argmax(0).byte().cpu().numpy(),
            np.where(valid, z * anchor, 0),
        )

    scale, _, initial = infer(np.stack([current, previous]))

    def millimeters(z):
        return encode(np.rint(np.clip(z, 0, 3) * 1000).astype("<u2"))

    if init_only:
        print(
            "RGB_INITIAL "
            + json.dumps(dict(relative_z=encode(initial.astype("<f4")), K=K.tolist())),
            flush=True,
        )
        return
    if depth is not None:
        print(
            "TEMPORAL_REFERENCE "
            + json.dumps(
                {
                    "predicted_mm": millimeters(initial),
                    "anchor_mm": millimeters(depth[::2, ::2]),
                    "K": K.tolist(),
                    "base_from_chest": pose.tolist(),
                }
            ),
            flush=True,
        )
    last = 0
    print("TEMPORAL_READY", flush=True)
    while header := sys.stdin.buffer.read(12):
        stamp, n = struct.unpack("!QI", header)
        if stamp <= last or not 0 < n < 4_000_000:
            raise ValueError("bad live input")
        packet = sys.stdin.buffer.read(n)
        if len(packet) != n:
            return
        start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(packet, "u1"), 1)
        if depth is None:
            frame = rgb_rectify(bgr, args)
        else:
            frame, _ = rectify(bgr[:, :, ::-1], zero, *args)
        if last and stamp - last > 1_000_000_000:
            model.reset()
            current = frame
        _, labels, z = infer(np.stack([frame, current]), scale)
        current, last = frame, stamp
        # Pixel coordinates and optical Z use the same rectified intrinsics.
        v, u = np.nonzero(z)
        xyz = (
            np.column_stack((2 * u, 2 * v, np.ones(len(u))))
            @ np.linalg.inv(K).T
            * z[v, u, None]
        )
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        keep = np.all((xyz > [0.02, -0.52, -0.1]) & (xyz < [0.85, 0.52, 0.75]), axis=1)
        xyz = np.rint(xyz[keep] * 1000).astype("<i2")
        colors = frame[2 * v[keep], 2 * u[keep]]
        result = {
            "stamp_ns": stamp,
            "optical_mm": millimeters(z),
            "xyz_mm": encode(xyz),
            "rgb": encode(colors),
            "labels": encode(labels),
            "ms": round((time.perf_counter() - start) * 1000, 1),
        }
        # Both anchored and relative streams label the original JPEG pixels.
        mx, my = maps(tuple(np.ravel(args[0])), tuple(args[1]), args[2])
        coords = np.column_stack(
            [grid[2 * v[keep], 2 * u[keep]] for grid in (mx, my)]
        )
        result["source_uv"] = encode(np.rint(coords).astype("<i2"))
        print("TEMPORAL_LIVE " + json.dumps(result), flush=True)
