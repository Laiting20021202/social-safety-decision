"""Post hoc separation of current and former carried-pouch locations."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from prepare import visits
from scipy.spatial import cKDTree
from volume import GRID, VOXEL

from predict import PRIMARY, digest

TREE = cKDTree(GRID)
MIN, MAX = GRID.min(axis=0), GRID.max(axis=0)
DISTANCES = (50, 75, 100)
METRICS = ("new_support", "old_support", "location_score", "seen_old_support")


def outside(points, lo, hi):
    offset = np.maximum(0, np.maximum(lo - points, points - hi))
    return np.linalg.norm(offset, axis=1) >= 2 * VOXEL


def eligible_points(pose, opposite, now, stock):
    pts = np.asarray(pose["pouch_surface_m"])
    mask = ((pts >= MIN) & (pts <= MAX)).all(axis=1)
    mask &= outside(pts, opposite["pouch_min_m"], opposite["pouch_max_m"])
    mask &= outside(pts, *stock)
    mask &= pts[:, 2] >= now["deck_z_m"] + 2 * VOXEL
    if "visitor_min_m" in now:
        mask &= outside(pts, now["visitor_min_m"], now["visitor_max_m"])
    for tip in now["fingertips_m"]:
        mask &= np.linalg.norm(pts - tip, axis=1) >= 3 * VOXEL
    return pts[mask]


def neighbours(points):
    # In a cubic grid, at most eight centers are within one voxel of a point.
    d, idx = TREE.query(points, k=8)
    return idx, d <= VOXEL


def supported(grid, lookup):
    idx, hit = lookup
    return (grid[idx].astype(bool) & hit).any(axis=1)


def compare(job):
    n, bag, folder, stock, checksum = job
    archive = folder / "maps" / f"{n:03d}.npz"
    assert digest(archive) == checksum
    with np.load(archive) as z:
        times = z["t"][~z["warm"]]
        maps = {key: np.unpackbits(z[key][~z["warm"]], axis=1) for key in PRIMARY}
    plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
    with (plant / "physics.jsonl").open() as stream:
        log = [json.loads(line) for line in stream]
    stamp = np.array([p["stamp_ns"] for p in log])
    nearest = np.array([np.argmin(np.abs(stamp - t)) for t in times])
    poses = [log[j] for j in nearest]
    centers = np.array([p["pouch_center_m"] for p in poses])
    valid = np.array([p["supplied"] for p in poses]) & (abs(stamp[nearest] - times) <= 65_000_000)
    results, counts = [], []
    for threshold in DISTANCES:
        candidates = 0
        for j in np.flatnonzero(valid):
            now = poses[j]
            displacement = np.linalg.norm(centers[:j] - centers[j], axis=1)
            prior = np.flatnonzero(valid[:j] & (displacement >= threshold / 1000))
            if not len(prior):
                continue
            candidates += 1
            i = prior[-1]
            old = poses[i]
            new_set = eligible_points(now, old, now, stock)
            old_set = eligible_points(old, now, now, stock)
            if min(len(new_set), len(old_set)) < 10:
                continue
            new_lookup, old_lookup = neighbours(new_set), neighbours(old_set)
            seen = supported(maps["single"][i], old_lookup)
            for key in PRIMARY:
                current = maps[key][j]
                new = supported(current, new_lookup)
                past = supported(current, old_lookup)
                results.append(
                    {
                        "attempt": n,
                        "threshold_mm": threshold,
                        "time_ns": times[j],
                        "past_ns": times[i],
                        "method": key,
                        "gap_s": (times[j] - times[i]) / 1e9,
                        "moved_mm": displacement[i] * 1000,
                        "new_n": len(new),
                        "old_n": len(past),
                        "seen_n": seen.sum(),
                        "new_support": new.mean(),
                        "old_support": past.mean(),
                        "location_score": (new.mean() + 1 - past.mean()) / 2,
                        "seen_old_support": past[seen].mean() if seen.any() else np.nan,
                    }
                )
        counts.append(
            {
                "attempt": n,
                "threshold_mm": threshold,
                "updates": len(times),
                "physics_ok": valid.sum(),
                "displaced": candidates,
                "paired": sum(r["threshold_mm"] == threshold for r in results) // 4,
            }
        )
    return results, counts


def summarize(df):
    by_visit = df.groupby(["threshold_mm", "method", "attempt"])[list(METRICS)].mean()
    averages, effects = [], []
    for threshold in DISTANCES:
        part = df[df.threshold_mm.eq(threshold)]
        table = by_visit.loc[threshold]
        for metric in METRICS:
            piv = table[metric].unstack(0).dropna()
            for key in PRIMARY:
                values = part[part.method.eq(key)][metric]
                averages.append(
                    {
                        "threshold_mm": threshold,
                        "metric": metric,
                        "method": key,
                        "visits": len(piv),
                        "pairs": values.count(),
                        "mean": piv[key].mean(),
                    }
                )
                if key == "temporal":
                    continue
                delta = (piv.temporal - piv[key]).to_numpy()
                rng = np.random.default_rng(20261216)
                low, high = np.quantile(
                    rng.choice(delta, (10000, len(delta))).mean(axis=1), [0.025, 0.975]
                )
                effects.append(
                    {
                        "threshold_mm": threshold,
                        "metric": metric,
                        "baseline": key,
                        "visits": len(delta),
                        "delta": delta.mean(),
                        "lower": low,
                        "upper": high,
                        "higher": (delta > 1e-12).sum(),
                        "same": (abs(delta) <= 1e-12).sum(),
                        "lower_count": (delta < -1e-12).sum(),
                    }
                )
    return pd.DataFrame(averages), pd.DataFrame(effects), by_visit.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    info = json.loads((args.output / "maps.json").read_text())
    hashes = {r["attempt"]: r["maps_sha"] for r in info}
    width, height, deck = np.load(args.output / "reference.npz")["sizes"]
    # Recover the exact bounding box of all three simulated meshes.
    from score import fish_geometry

    fish_geometry.SIZE[1:] = width, height
    xyz = fish_geometry.shell()[0]
    points = np.vstack([xyz + [x, -0.056, deck - xyz[:, 2].min()] for x in (0.369, 0.406, 0.443)])
    stock = points.min(axis=0), points.max(axis=0)
    jobs = [
        (n, bag, args.output, stock, hashes[n]) for n, bag, _, _ in visits(args.root) if n in hashes
    ]
    assert len(jobs) == len(hashes) == 80
    with Pool(args.workers) as pool:
        batches = pool.map(compare, jobs)
    df = pd.DataFrame([r for b, _ in batches for r in b])
    flow = pd.DataFrame([r for _, b in batches for r in b])
    assert flow.paired.sum() * len(PRIMARY) == len(df)
    assert (df.time_ns > df.past_ns).all() and (df.moved_mm >= df.threshold_mm).all()
    assert not df.duplicated(["attempt", "threshold_mm", "time_ns", "method"]).any()
    assert df.groupby(["attempt", "threshold_mm", "time_ns"]).size().eq(4).all()
    avg, effects, individual = summarize(df)
    for name, values in (
        ("pairs", df),
        ("flow", flow),
        ("summary", avg),
        ("paired", effects),
        ("visits", individual),
    ):
        values.to_csv(
            args.output / "analysis" / f"motion_{name}.csv", index=False, float_format="%.12g"
        )
    print(flow.groupby("threshold_mm").sum().to_string())
    print(avg[avg.threshold_mm.eq(75)].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
