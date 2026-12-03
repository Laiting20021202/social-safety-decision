"""Train shared-observation RBF and ACT policies using whole-session splits."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from multimodal_policy import (ActionChunkTransformer, HORIZON, PERIOD, PHASES, features,
                               normalize, rbf_features)
from policy import Arm
from study_temporal import file_hash, image


def segments(s):
    pairs = s["transfer_frames"]
    return [(0, a, b) for a, b in pairs] + [(1, b, c) for (_, b), (c, _) in zip(pairs, pairs[1:])]


def read_record(root, spec):
    folder = root/spec["session"]
    frames = folder/"frames.jsonl"
    if file_hash(frames) != spec["frame_index_sha256"]:
        raise ValueError("Frame manifest does not match the frozen split")
    rows = [json.loads(s) for s in frames.read_text().splitlines()]
    stamps = np.array([r["stamps"]["joint_ns"] for r in rows], dtype=np.int64)
    if not np.all(np.diff(stamps) > 0):
        raise ValueError("Non-advancing joint receipt in archive")
    return folder, rows, (stamps - stamps[0])*1e-9


def dataset(records, specs, cache, phase_time):
    data = []
    for (folder, rows, ts), spec in zip(records, specs):
        with np.load(cache/(folder.name+".npz")) as temporal:
            if str(temporal["frames_sha256"]) != spec["frame_index_sha256"]:
                raise ValueError("Stale MASt3R cache")
            ix, grids = temporal["index"], temporal["grid"]
        q = np.array([r["q"][:8] for r in rows])
        for phase, start, end in segments(spec):
            for i in range(start, end):
                times = ts[i] + PERIOD*np.arange(1, HORIZON+1)
                if times[-1] > ts[end]:
                    break
                goal = np.stack([np.interp(times, ts, axis) for axis in q.T], 1)
                # Phase origin is the known state-machine transition. Its duration
                # is estimated on training episodes, never on the current segment.
                progress = min(1., (ts[i]-ts[start])/phase_time[phase])
                rgb = np.stack([cv2.resize(image(folder/rows[i]["views"][v]["rgb"]),
                                (32, 24), interpolation=cv2.INTER_AREA) for v in ("chest", "left")])
                j = np.searchsorted(ix, i, side="right") - 1
                grid = grids[j] if j >= 0 and ts[i]-ts[ix[j]] <= .65 else None
                color, g, state = features(rgb, grid, q[i], rows[i]["effort"][:8], PHASES[phase], progress)
                data.append((color, g, state, (goal-q[i]).astype(np.float32), q[i]))
    return [np.stack(group) for group in zip(*data)]


def regression(rgb, grid, state, y, regularization):
    design = rbf_features(rgb, grid, state, state[:, 27])
    ridge = regularization * np.eye(design.shape[1])
    return np.linalg.solve(design.T@design+ridge, design.T@y.reshape(len(y), -1))


def scores(pred, y, q, arm):
    err = pred-y
    metric = dict(arm_mae_deg=float(np.rad2deg(np.abs(err[:, :, :7]).mean())),
                  last_arm_mae_deg=float(np.rad2deg(np.abs(err[:, -1, :7]).mean())),
                  finger_mae_mm=float(1000*np.abs(err[:, :, 7]).mean()))
    # Last lookahead ends 0.8 s after the current frame. Compare the same FK.
    tip_err = [arm.fk(a)[:3, 3]-arm.fk(b)[:3, 3] for a, b in
               zip(q+pred[:, -1], q+y[:, -1])]
    metric["last_tcp_rmse_mm"] = float(1000*np.sqrt(np.square(tip_err).sum(1).mean()))
    return {k: round(v, 4) for k, v in metric.items()}


def dropout_inputs(c, g, s, rng):
    color, grid, state = c.copy(), g.copy(), s.copy()
    mask_c = rng.random(len(s)) < .12
    mask_g = rng.random(len(s)) < .16
    mask_e = rng.random((len(s), 8)) < .12
    color[mask_c] = 0
    grid[mask_g] = 0
    state[mask_c, 24] = 0
    state[mask_g, 25] = 0
    state[:, 8:16][mask_e] = 0
    state[:, 16:24][mask_e] = 0
    return color, grid, state


def train(args):
    spec = json.loads(args.split.read_text())
    specs = [*spec["train"], spec["holdout"]]
    if len({s["session"] for s in specs}) != len(specs):
        raise ValueError("Training and test sessions must be disjoint")
    records = [read_record(args.demos, s) for s in specs]
    phase_time = [float(np.median([ts[b]-ts[a] for (_, _, ts), s in zip(records[:-1], specs[:-1])
                                   for k, a, b in segments(s) if k == p])) for p in range(2)]
    c, g, s, y, _ = dataset(records[:-1], specs[:-1], args.cache, phase_time)
    h_c, h_g, h_s, h_y, h_q = dataset(records[-1:], specs[-1:], args.cache, phase_time)
    params = dict(s_mean=s[:, :16].mean(0), s_scale=np.maximum(.0001, s[:, :16].std(0)),
                  g_mean=g[s[:, 25]>0].mean(0), g_scale=np.maximum(.01, g[s[:, 25]>0].std(0)),
                  y_scale=np.maximum(np.array([.003]*7+[.0001], np.float32),
                                     y.reshape(-1, 8).std(0)))
    s, g = normalize(s, g, params)
    h_s, h_g = normalize(h_s, h_g, params)
    # Identical nominal and missing-input training examples for both families.
    aug = dropout_inputs(c, g, s, np.random.default_rng(args.seed))
    c, g, s = [np.concatenate([x, z]) for x, z in zip((c, g, s), aug)]
    y = np.concatenate([y, y])/params["y_scale"]
    weights = regression(c, g, s, y, 8.0)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"multimodal-rbf.npz", **params, rbf_weights=weights,
                        phase_durations_s=phase_time, horizon_s=PERIOD*np.arange(1,HORIZON+1))
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = ActionChunkTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.0001)
    x = [torch.from_numpy(a).to(device) for a in (c, g, s, y)]
    losses = []
    for epoch in range(args.epochs):
        model.train()
        batchloss = []
        for ids in torch.randperm(len(s), device=device).split(64):
            pred, kl = model(x[0][ids], x[1][ids], x[2][ids], x[3][ids])
            loss = F.l1_loss(pred, x[3][ids])+.02*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            batchloss.append(float(loss.detach()))
        losses.append(round(float(np.mean(batchloss)), 5))
    tfile = args.out/"multimodal-act.npz"
    np.savez_compressed(tfile, **{k: v.numpy() for k, v in model.cpu().state_dict().items()})
    model.eval()
    arm = Arm(records[-1][0]/"robot.urdf")
    metrics = {}
    for label, without in (("full", ()), ("without_geometry", ("geo",)),
                           ("without_effort", ("effort",)), ("without_rgb", ("rgb",))):
        rgb, grid, state = h_c.copy(), h_g.copy(), h_s.copy()
        if "geo" in without:
            grid[:] = 0
            state[:, 25] = 0
        if "effort" in without:
            state[:, 8:24] = 0
        if "rgb" in without:
            rgb[:] = 0
            state[:, 24] = 0
        dx = rbf_features(rgb, grid, state, state[:, 27])
        ridge = (dx@weights).reshape(-1,HORIZON,8)*params["y_scale"]
        pred = []
        with torch.inference_mode():
            for i in range(0, len(rgb), 32):
                inp = [torch.from_numpy(a[i:i+32]) for a in (rgb, grid, state)]
                pred.append(model(*inp)[0].numpy()*params["y_scale"])
        act = np.concatenate(pred)
        metrics[label] = dict(rbf=scores(ridge, h_y, h_q, arm), act=scores(act, h_y, h_q, arm))
    geometry_counts = {}
    for sp in specs:
        with np.load(args.cache/(sp["session"]+".npz")) as f:
            geometry_counts[sp["session"]] = len(f["grid"])
            head_hash, backbone_hash = str(f["head"]), str(f["backbone"])
    result = dict(train_sessions=[a["session"] for a in specs[:-1]], test_session=specs[-1]["session"],
                  trained_rows=len(s)//2, heldout_rows=len(h_s), holdout_grid_present=int(h_s[:,25].sum()),
                  full_geometry_frames=geometry_counts, grid_head_sha256=head_hash,
                  backbone_sha256=backbone_hash, phase_reference_s=phase_time,
                  labels="Future measured right arm positions and finger aperture. Expert motor commands unavailable.",
                  input_effort="Measured right seven joint efforts (Nm) and right finger joint effort (N), not pad pressure.",
                  control="Measured q at time t plus future displacements, 8 outputs at 10 Hz; no hindsight endpoint conditioning.",
                  horizon_s=.8, seed=args.seed, epochs=args.epochs, parameters=sum(p.numel() for p in model.parameters()),
                  split_manifest_sha256=file_hash(args.split), loss_by_epoch=losses,
                  zero_motion=scores(np.zeros_like(h_y), h_y, h_q, arm), heldout=metrics,
                  models={p.name:file_hash(p) for p in (tfile, args.out/"multimodal-rbf.npz")})
    (args.out/"multimodal-training.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(metrics["full"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("demos", "split", "cache", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=814)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cv2.setNumThreads(0)
    train(p.parse_args())
