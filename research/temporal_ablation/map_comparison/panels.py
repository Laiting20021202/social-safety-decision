"""Extract auditable, same-image examples with per-vertex 3D support."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from prepare import visits
from score import fish_geometry

from motion import eligible_points, neighbours, supported
from predict import PRIMARY, digest


def select_motion(analysis):
    sample = pd.read_csv(analysis / "motion_pairs.csv")
    cols = ["new_support", "old_support"]
    table = sample[sample.threshold_mm.eq(75)].pivot(
        index=["attempt", "time_ns", "past_ns"], columns="method", values=cols
    )
    avg = pd.read_csv(analysis / "motion_summary.csv")
    target = avg[avg.threshold_mm.eq(75)].set_index(["metric", "method"])["mean"]
    difference = (table - target.loc[table.columns].values).abs().sum(axis=1)
    key = difference.idxmin()
    n, t, earlier = map(int, key)
    return dict(
        example="moving",
        attempt=n,
        time_ns=t,
        past_ns=earlier,
        **{k: float(table.loc[key, ("new_support", k)]) for k in PRIMARY},
    )


def motion_points(bag, now, past, sizes):
    plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
    with (plant / "physics.jsonl").open() as f:
        log = [json.loads(line) for line in f]
    poses = [min(log, key=lambda row: abs(row["stamp_ns"] - t)) for t in (now, past)]
    width, height, deck = sizes
    fish_geometry.SIZE[1:] = width, height
    xyz = fish_geometry.shell()[0]
    points = np.vstack([xyz + [x, -0.056, deck - xyz[:, 2].min()] for x in (0.369, 0.406, 0.443)])
    bounds = points.min(axis=0), points.max(axis=0)
    return [eligible_points(p, other, poses[0], bounds) for p, other in (poses, poses[::-1])]


def project(points, frame, cam):
    transform = np.array(frame["T"][cam])
    intr = np.array(frame["K"][cam]).reshape(3, 3)
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    z = local[:, 2]
    uv = local[:, :2] / np.maximum(z[:, None], 1e-6) * intr.diagonal()[:2] + intr[:2, 2]
    valid = (z > 0.025) & ((uv >= 0) & (uv < [640, 360])).all(axis=1)
    return np.where(valid[:, None], uv, -1).round(3).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = args.output
    images = folder / "panels"
    images.mkdir(exist_ok=True)
    examples = pd.read_csv(folder / "analysis/examples.csv").to_dict("records")
    examples.append(select_motion(folder / "analysis"))
    pair = pd.read_csv(folder / "analysis/joint_example.csv").to_dict("records")[0]
    examples.append(
        {
            "example": "joint",
            **{k: pair[k] for k in ("attempt", "time_ns", "past_ns")},
            **{method: pair["new_support_" + method] for method in PRIMARY},
        }
    )
    ref = np.load(folder / "reference.npz")
    bags = {n: bag for n, bag, _, _ in visits(args.root)}
    for row in examples:
        n, t = row["attempt"], row["time_ns"]
        src = args.base / "dense" / "inputs" / f"{n:03d}"
        frames = json.loads((src / "inputs.json").read_text())["frames"]
        f = next(item for item in frames if item["t"] == t)
        for c in range(2):
            img = src / f"{t}-{c}.jpg"
            assert digest(img) == f["sha"][c]
            shutil.copyfile(img, images / f"{row['example']}-{c}.jpg")
        targets = (
            [ref["front"]]
            if "past_ns" not in row
            else motion_points(bags[n], t, row["past_ns"], ref["sizes"])
        )
        if row["example"] == "joint":
            targets = [targets[0], ref["front"]]
        row["sets"] = []
        with np.load(folder / "maps" / f"{n:03d}.npz") as maps:
            (i,) = np.flatnonzero(maps["t"] == t)
            for j, points in enumerate(targets):
                lookup = neighbours(points)
                sets = {"uv": [project(points, f, c) for c in range(2)]}
                for method in PRIMARY:
                    mask = supported(np.unpackbits(maps[method][i]), lookup)
                    if j == 0:
                        assert abs(mask.mean() - row[method]) < 1e-9
                    elif row["example"] == "joint":
                        assert abs(mask.mean() - pair["coverage_" + method]) < 1e-9
                    sets[method] = mask.astype(int).tolist()
                row["sets"].append(sets)
        print(n, t, row["example"], len(points), [round(row[m], 4) for m in PRIMARY])
        for points in row["sets"]:
            uv = np.array(points["uv"][0])
            print("Chest projected, bounds:", (uv[:, 0] >= 0).sum(), uv.min(axis=0), uv.max(axis=0))
        # Serialize nanosecond timestamps as strings so browsers do not round them.
        for field in ("time_ns", "past_ns"):
            if field in row:
                row[field] = str(row[field])
    (images / "examples.json").write_text(json.dumps(examples, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
