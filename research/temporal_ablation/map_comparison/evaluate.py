"""Score frozen maps against the existing shelf reference and exact exposure joins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from diagnostics import coverage_at_count
from prepare import visits
from scipy.spatial import cKDTree
from score import GRID, VOXEL, fish_geometry, reference

from predict import METHODS, PRIMARY, digest

KEYS = ["attempt", "time_ns"]
METRICS = [
    "coverage",
    "matched",
    "tight",
    "stock_f1",
    "near_share",
    "stock_recall",
    "off_surface",
    "cells",
]
STRATA = ("all", "low", "partial", "strong")


def geometry(root, info):
    """Read reference geometry only after predictions are saved and hashed."""
    trials = {r["attempt"]: r["trial"] for r in info}
    sizes = []
    for n, bag, _, _ in visits(root):
        if n not in trials:
            continue
        assert trials[n] == bag.parent.name
        plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
        dev = json.loads((plant / "device.json").read_text())
        with (plant / "physics.jsonl").open() as f:
            deck = json.loads(next(f))["deck_z_m"]
        sizes.append((*dev["print_size_m"], deck))
    assert len(sizes) == 80 and len(set(sizes)) == 1
    region, _, near, links, front = reference(*sizes[0])
    xyz = fish_geometry.shell()[0]
    stock = np.vstack([xyz + [x, -0.056, deck - xyz[:, 2].min()] for x in (0.369, 0.406, 0.443)])
    assert len(front) == 1485 and np.array_equal(front, stock[: len(front)])

    def adjacency(points, radius):
        mat = (
            cKDTree(GRID[region])
            .sparse_distance_matrix(cKDTree(points), radius, output_type="coo_matrix")
            .tocsr()
        )
        mat.data[:] = 1
        return mat.astype(np.int16)

    return (
        region,
        near,
        links.astype(np.int16),
        adjacency(front, VOXEL / 2),
        adjacency(stock, VOXEL),
        front,
        sizes[0],
    )


def observed(path):
    fields = KEYS + [
        "trial",
        "side",
        "condition",
        "hand_speed",
        "cohort",
        "mode",
        "block_chest",
        "block",
        "front_covered",
        "support",
        "off_surface",
    ]
    original = pd.read_csv(path, usecols=fields)
    ref = original[original.cohort.eq("full") & original["mode"].isin(["off", "on"])]
    assert len(ref) == 19240 and not ref.duplicated(KEYS + ["mode"]).any()
    meta = ref[ref["mode"].eq("off")].drop(
        columns=["cohort", "mode", "front_covered", "support", "off_surface"]
    )
    assert meta.groupby(["side", "condition", "hand_speed"]).attempt.nunique().eq(10).all()
    return ref, meta.sort_values(KEYS)


def metrics(cells, near, links, tight, stock, budget):
    n = cells.sum(axis=1)
    covered = (links.T @ cells.T).T
    hits = (covered > 0).sum(axis=1)
    correct = cells[:, near].sum(axis=1)
    precision = correct / np.maximum(n, 1)
    recall = ((stock.T @ cells.T) > 0).mean(axis=0)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    equal = [coverage_at_count(s, k, nn) for s, k, nn in zip(n, budget, covered)]
    return {
        "front_covered": hits,
        "coverage": hits / len(covered[0]),
        "matched": equal,
        "tight": ((tight.T @ cells.T) > 0).mean(axis=0),
        "cells": n,
        "support": correct,
        "off_surface": n - correct,
        "near_share": np.where(n > 0, precision, np.nan),
        "stock_recall": recall,
        "stock_f1": f1,
    }


def score_maps(base, root, output):
    info = json.loads((output / "maps.json").read_text())
    assert len(info) == 80
    for row in info:
        assert digest(output / "maps" / f"{row['attempt']:03d}.npz") == row["maps_sha"]
    ref, meta = observed(base / "analysis" / "exposures.csv")
    region, near, links, tight, stock, front, sizes = geometry(root, info)
    np.savez_compressed(
        output / "reference.npz",
        region=region,
        front=front,
        near=near,
        centers=GRID[region],
        sizes=sizes,
    )
    print(
        "Stock dimensions, ROI cells, stock samples",
        sizes,
        region.sum(),
        stock.shape[1],
        flush=True,
    )
    data = []
    for n, visit in meta.groupby("attempt"):
        with np.load(output / "maps" / f"{n:03d}.npz") as maps:
            eligible = ~maps["warm"]
            assert np.array_equal(maps["t"][eligible], visit.time_ns.to_numpy())
            cells = {key: np.unpackbits(maps[key][eligible], axis=1)[:, region] for key in METHODS}
        budget = np.minimum.reduce([cells[key].sum(axis=1) for key in PRIMARY])
        for key, grid in cells.items():
            # The count control only includes primary methods.
            stats = metrics(
                grid, near, links, tight, stock, budget if key in PRIMARY else grid.sum(axis=1)
            )
            if key not in PRIMARY:
                stats["matched"] = np.nan
            data.append(visit.assign(method=key, budget=budget, **stats))
    df = pd.concat(data, ignore_index=True)
    assert len(df) == 9620 * len(METHODS) and not df.duplicated(KEYS + ["method"]).any()
    for k, old in (("single", "off"), ("temporal", "on")):
        cols = ["front_covered", "support", "off_surface"]
        expected = ref[ref["mode"].eq(old)].set_index(KEYS)[cols].sort_index()
        got = df[df.method.eq(k)].set_index(KEYS)[cols].sort_index()
        assert got.index.equals(expected.index) and np.array_equal(got.values, expected.values)
    assert not (df.matched > df.coverage + 1e-12).any()
    return df


def summarize(df):
    averages, effects, visits_out = [], [], []
    for group in STRATA:
        part = df if group == "all" else df[df.block.eq(group)]
        means = part.groupby(["attempt", "method"])[METRICS].mean()
        counts = part.groupby(["attempt", "method"]).size()
        visits_out.append(means.assign(updates=counts, stratum=group).reset_index())
        for method in METHODS:
            visit_values = means.xs(method, level="method")
            frame = part[part.method.eq(method)]
            averages.append(
                dict(
                    stratum=group,
                    method=method,
                    visits=len(visit_values),
                    updates=len(frame),
                    empty_maps=int(frame.cells.eq(0).sum()),
                    zero_budget=int(frame.budget.eq(0).sum()),
                    **visit_values.mean().to_dict(),
                )
            )
        for metric in METRICS:
            pivot = means[metric].unstack()
            for method in METHODS:
                if method == "temporal":
                    continue
                diff = (pivot.temporal - pivot[method]).dropna().values
                if not len(diff):
                    continue
                rng = np.random.default_rng(20261216)
                bootstrap = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
                lo, hi = np.quantile(bootstrap, [0.025, 0.975])
                effects.append(
                    {
                        "stratum": group,
                        "metric": metric,
                        "baseline": method,
                        "visits": len(diff),
                        "delta": diff.mean(),
                        "lower": lo,
                        "upper": hi,
                        "higher": (diff > 1e-12).sum(),
                        "same": (abs(diff) <= 1e-12).sum(),
                        "lower_count": (diff < -1e-12).sum(),
                    }
                )
    return pd.DataFrame(averages), pd.DataFrame(effects), pd.concat(visits_out, ignore_index=True)


def examples(df, averages):
    table = df[df.method.isin(PRIMARY)].pivot(
        index=KEYS + ["block", "block_chest"], columns="method", values="coverage"
    )
    result = []
    for group in STRATA[1:]:
        sub = table[table.index.get_level_values("block") == group].sort_index()
        target = averages[averages.stratum.eq(group)].set_index("method").coverage
        dev = (sub - target[sub.columns]).abs().sum(axis=1)
        result.append(sub.loc[[dev.idxmin()]].assign(example=group))
    gap = sub[["octomap", "bgk"]].max(axis=1) - sub.temporal
    result.append(sub.loc[[gap.idxmax()]].assign(example="largest_deficit"))
    return pd.concat(result).reset_index()[["example", *KEYS, "block_chest", *PRIMARY]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    df = score_maps(args.base, args.root, args.output)
    out = args.output / "analysis"
    out.mkdir(exist_ok=True)
    avg, effects, visits_out = summarize(df)
    for name, table in (
        ("exposures", df),
        ("summary", avg),
        ("paired", effects),
        ("visits", visits_out),
        ("examples", examples(df, avg)),
    ):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
    print(avg[avg.stratum.eq("strong")].round(5).to_string(index=False))
    print(effects[(effects.stratum == "strong") & (effects.metric == "coverage")].round(5))


if __name__ == "__main__":
    main()
