"""Self-contained, read-only view of both recorded demos and the paired mesh scores."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import visits
from score import reference


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def timeline(rows, small=False):
    # Fixed margins let the HTML time cursor use the same linear scale.
    fig = plt.figure(figsize=(5, 1.65) if small else (10, 1.65), dpi=175)
    ax = fig.add_axes([0.064, 0.27, 0.916, 0.67])
    x = [r["time"] for r in rows]
    for key, color, style, marker in [("on", "#007866", "-", "o"), ("off", "#944b17", "--", "s")]:
        y = [100 * r[key] for r in rows]
        ax.plot(x, y, color=color, ls=style, linewidth=1.6, marker=marker, ms=2.8, clip_on=False)
    ax.set(xlim=(0, 36), ylim=(0, 100))
    ax.set_xticks(range(0, 37, 6 if small else 3))
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.spines[["top", "right"]].set_visible(False)
    for k in ["bottom", "left"]:
        ax.spines[k].set_color("#bbc5c7")
    ax.tick_params(
        axis="both", colors="#405267", labelsize=7 if small else 9, length=0, pad=2 if small else 6
    )
    ax.grid(axis="y", color="#cbd4dc", linestyle=":", linewidth=0.8)
    ax.set_axisbelow(True)
    result = io.BytesIO()
    fig.savefig(result, format="png", facecolor="white")
    plt.close(fig)
    return encode(result.getvalue())


def demo(n, bag, base):
    plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
    device = json.loads((plant / "device.json").read_text())
    with (plant / "physics.jsonl").open() as f:
        deck = json.loads(next(f))["deck_z_m"]
    region, _, _, links, front = reference(*device["print_size_m"], deck)
    assert len(front) == 33 * 45
    folder = base / "inputs" / f"{n:03d}"
    inputs = json.loads((folder / "inputs.json").read_text())
    with (base / "scores" / f"{n:03d}.csv").open() as f:
        truth = {(int(r["time_ns"]), r["mode"]): r for r in csv.DictReader(f)}
    frames = []
    with np.load(base / "predictions" / f"{n:03d}" / "outputs.npz") as z:
        support = {
            m: z[m + "_mem"].reshape(len(inputs["frames"]), -1)[:, region] > 76
            for m in ("off", "on")
        }
    for j, item in enumerate(inputs["frames"]):
        if item["warm"]:
            continue
        t = item["t"]
        block = truth[t, "off"]["block_chest"]
        row = {
            "time": (t - inputs["enter"]) / 1e9,
            "stamp": str(t),
            "block": float(block) if block else None,
            "rgb": [encode((folder / f"{t}-{i}.jpg").read_bytes()) for i in range(2)],
        }
        for branch in support:
            mask = (links.T @ support[branch][j]) > 0
            assert mask.sum() == int(truth[t, branch]["front_covered"])
            row[branch] = float(mask.mean())
            row[branch + "Mask"] = encode(np.packbits(mask.reshape(45, 33)[::-1]).tobytes())
        frames.append(row)
    heavy = [i for i, r in enumerate(frames) if (r["block"] or 0) >= 0.5]
    assert heavy and 0 <= frames[0]["time"] <= frames[-1]["time"] <= 36
    return dict(
        frames=frames,
        initial=heavy[len(heavy) // 2],
        plot=timeline(frames),
        compact=timeline(frames, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    examples = [demo(n, bag, args.base) for n, bag, _, _ in visits(args.root) if n >= 100]
    assert len(examples) == 2
    page = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__EXAMPLES__", json.dumps(examples))
    )
    (args.base / "OpenArm_Temporal_Viewer.html").write_text(page)
