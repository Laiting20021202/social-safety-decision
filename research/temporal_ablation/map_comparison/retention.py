"""Exploratory offline sensitivity to forgetting and clearing. No deployment."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from prepare import visits
from score import fish_geometry, reference

from motion import eligible_points, neighbours, supported
from predict import protected

# Linux fork workers share reference meshes and the two immutable cohort indices.
base, data, folder = map(Path, sys.argv[1:4])
sizes = np.load(folder / "reference.npz")["sizes"]
region, _, near, links, front = reference(*sizes)
index, valid = neighbours(front)
xyz = fish_geometry.shell()[0]
stock = np.vstack([xyz + [x, -0.056, sizes[2] - xyz[:, 2].min()] for x in (0.369, 0.406, 0.443)])
bounds = stock.min(axis=0), stock.max(axis=0)
idx, good = neighbours(stock)
static = pd.read_csv(folder / "analysis/exposures.csv")
heavy = static[(static["method"] == "temporal") & (static.block == "strong")].set_index(
    ["attempt", "time_ns"]
)
pairs = pd.read_csv(folder / "analysis/motion_pairs.csv")
pairs = pairs[(pairs.threshold_mm == 75) & (pairs.method == "temporal")].set_index(
    ["attempt", "time_ns"]
)
settings = ["bytes_default", "no_decay", "no_clear", "neither"]


def run(job):
    n, bag = job
    plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
    with (plant / "physics.jsonl").open() as stream:
        log = [json.loads(line) for line in stream]
    stamp = np.array([p["stamp_ns"] for p in log])
    src = base / "dense/predictions" / f"{n:03d}"
    with np.load(src / "outputs.npz") as z:
        surface = z["surface"].reshape(-1, len(region))
        miss = (z["free"].reshape(-1, len(region)) > 0) & (surface < 31)
    h = protected(json.loads((src / "record.json").read_text())).reshape(surface.shape)
    with np.load(folder / "maps" / f"{n:03d}.npz") as f:
        times = f["t"]
        control = f["temporal_bytes"]
        production = np.unpackbits(f["temporal"], axis=1)
    state = np.zeros((4, len(region)), np.float32)
    seen = np.zeros(len(front), bool)
    rows = []
    for i, t in enumerate(times):
        x = surface[i].astype("f4") / 255.0
        # Factorial check in the fixed order above. Trigger changes only in
        # this offline calculation, never in the recorded application.
        decay = np.where(miss[i], 0.0, 0.97)
        y = np.stack(
            [
                np.maximum(x, decay * state[0]),
                np.maximum(x, np.where(miss[i], 0.0, 1.0) * state[1]),
                np.maximum(x, 0.97 * state[2].astype(float)),
                np.maximum(x, state[3]),
            ]
        ).astype("f4")
        np.copyto(state, y, where=h[i] == 0)
        values = np.rint(y * 255) > 76
        assert np.array_equal(np.packbits(values[0]), control[i])
        seen |= ((surface[i, index] > 76) & valid).any(axis=1)
        fixed = (n, t) in heavy.index
        moving = (n, t) in pairs.index
        if not (fixed or moving):
            continue
        if moving:
            past = pairs.loc[(n, t), "past_ns"]
            now = log[np.argmin(abs(stamp - t))]
            old = log[np.argmin(abs(stamp - past))]
            a = neighbours(eligible_points(now, old, now, bounds))
            b = neighbours(eligible_points(old, now, now, bounds))
        for name, grid in zip(["archived"] + settings, [production[i], *values]):
            r = {"attempt": n, "time_ns": t, "diagnostic": name}
            if fixed:
                support = supported(grid, (index, valid))
                if name == "archived":
                    assert support.sum() == heavy.loc[(n, t), "front_covered"]
                cells = grid[region]
                p = cells[near].sum() / max(1, cells.sum())
                recall = supported(grid, (idx, good)).mean()
                r.update(
                    heavy=support.mean(),
                    lost_after_seen=(seen & ~support).mean(),
                    never_seen=(~seen).mean(),
                    stock_f1=2 * p * recall / max(1.0e-12, p + recall),
                    off_surface=cells[~near].sum(),
                )
            if moving:
                new = supported(grid, a).mean()
                old_support = supported(grid, b).mean()
                if name == "archived":
                    assert abs(new - pairs.loc[(n, t), "new_support"]) < 1e-10
                    assert abs(old_support - pairs.loc[(n, t), "old_support"]) < 1e-10
                r.update(new=new, old=old_support, position=(new + 1 - old_support) / 2)
            rows.append(r)
    return rows


if __name__ == "__main__":
    with Pool(7) as pool:
        groups = pool.map(run, [(n, bag) for n, bag, _, _ in visits(data) if n <= 82])
    df = pd.DataFrame([r for batch in groups for r in batch])
    out = folder / "diagnostic"
    out.mkdir(exist_ok=True)
    assert df.groupby("diagnostic").heavy.count().eq(3176).all()
    assert df.groupby("diagnostic").new.count().eq(4195).all()
    per = df.drop(columns=["time_ns"]).groupby(["attempt", "diagnostic"]).mean()
    agg = per.groupby("diagnostic").mean()
    for name, table in [
        ("samples", df),
        ("visits", per.reset_index()),
        ("summary", agg.reset_index()),
    ]:
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
    print(agg.round(6).to_string())
