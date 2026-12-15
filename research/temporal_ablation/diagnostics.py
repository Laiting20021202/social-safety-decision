"""Post hoc controls for surface density and the scene packet's pouch threshold."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from prepare import visits
from score import MODES, reference, VOXEL, GRID


def coverage_at_count(population, draws, neighbours):
    """Expected covered fraction for uniform sampling without replacement."""
    assert 0 <= draws <= population and neighbours.max() <= population
    # For m neighbours the miss probability is C(N-k,m) / C(N,m).
    index = np.arange(int(neighbours.max()))
    miss = np.maximum(0, population - draws - index) / (population - index)
    hit = 1 - np.r_[1.0, np.cumprod(miss)]
    return float(hit[neighbours].mean())


def run(root, base):
    out = base / "controls"
    out.mkdir(exist_ok=True)
    for n, bag, _, _ in visits(root):
        folder = base / "predictions" / f"{n:03d}"
        dest = out / f"{n:03d}.csv"
        if dest.exists() or not (folder / "record.json").exists():
            continue
        plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
        device = json.loads((plant / "device.json").read_text())
        with (plant / "physics.jsonl").open() as stream:
            deck = json.loads(next(stream))["deck_z_m"]
        region, stock, _, links, front = reference(*device["print_size_m"], deck)
        close = (
            cKDTree(GRID[region])
            .sparse_distance_matrix(cKDTree(front), VOXEL / 2, output_type="coo_matrix")
            .tocsr()
        )
        close.data[:] = 1
        frames = json.loads((folder / "record.json").read_text())
        with np.load(folder / "outputs.npz") as z:
            current = z["surface"]
            assert np.array_equal(current, z["off_mem"])
            assert np.array_equal(current, z["features_mem"])

            def samples(key):
                return z[key].reshape(len(frames), -1)[:, region]

            mem = {m: samples(m + "_mem") > 76 for m in MODES}
            probs = {m: samples(m + "_pouch") for m in MODES}
        rows = []
        for i, f in enumerate(frames):
            if f["warm"]:
                continue
            k = int(min(mem[m][i].sum() for m in MODES))
            for mode in MODES:
                active = mem[mode][i]
                nn = (links.T @ active).astype(int)
                # The uint8 bin at exactly 153 straddles the runtime cutoff of .60.
                # Count every ambiguous cell as either absent or present.
                prob = probs[mode][i]
                strict = prob >= 154
                inclusive = prob >= 153
                rows.append(
                    dict(
                        attempt=n,
                        time_ns=f["t"],
                        mode=mode,
                        matched_count=k,
                        equal_count_coverage=coverage_at_count(int(active.sum()), k, nn),
                        close_coverage=float(((close.T @ active) > 0).mean()),
                        candidate_tp_min=int((strict & stock).sum()),
                        candidate_tp_max=int((inclusive & stock).sum()),
                        candidate_fp_min=int((strict & ~stock).sum()),
                        candidate_fp_max=int((inclusive & ~stock).sum()),
                        candidate_iou_min=(strict & stock).sum() / (inclusive | stock).sum(),
                        candidate_iou_max=(inclusive & stock).sum() / (strict | stock).sum(),
                    )
                )
        temp = dest.with_suffix(".tmp")
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(dest)
        print("controls", n, len(rows) // 4, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    run(a.root, a.base)
