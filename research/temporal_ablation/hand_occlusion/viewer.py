"""Make a standalone, frame-by-frame evidence reader using unmodified rosbag JPEGs."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
from score import reference

from pack import lines


def read(base, key):
    audit = json.loads((base / "audit" / f"{key}.json").read_text())
    folder = base / "inputs" / key
    info = json.loads((folder / "inputs.json").read_text())
    sim = next((base / "live" / info["trial"] / "evidence").glob("isaac-grasp-*"))
    deck = next(lines(sim / "physics.jsonl"))["deck_z_m"]
    roi, _, _, neighbours, front = reference(
        *json.loads((sim / "device.json").read_text())["print_size_m"], deck
    )
    uv = front[:, 1:].copy()
    uv = 1 - (uv - uv.min(0)) / np.ptp(uv, axis=0)
    derived = base / "scores"
    modes = ["off", "on"]

    def index(name):
        with (derived / f"{key}-{name}.csv").open() as stream:
            return {(int(r["t"]), r["mode"]): r for r in csv.DictReader(stream)}

    scored = index("scene")
    boxes = index("updates")
    raw = {
        int(x["t"]): x
        for x in csv.DictReader((base / "analysis/visibility.csv").open())
        if x["trial"] == info["trial"]
    }
    seq = info["frames"]
    with np.load(base / "predictions" / key / "outputs.npz") as z:
        masks = {m: z[m + "_mem"].reshape(len(seq), -1)[:, roi] > 76 for m in modes}
    photos = []
    for i, f in enumerate(seq):
        t = f["t"]
        if (t, "on") not in scored:
            continue
        item = raw[t]
        sample = min(audit["speeds"], key=lambda pair: abs(pair[0] - t))
        row = dict(
            stamp=str(t),
            sim=round(float(item["sim_s"]), 3),
            time=round((t - info["enter"]) * 1e-9, 3),
            states=[item["h0_category"], item["h1_category"]],
            masked=int(item["blocked"]),
            both=int(item["dual_hidden"]),
            stop=int(item["stop_active"]),
            speed=round(sample[1], 3) if abs(sample[0] - t) <= 45_000_000 else None,
            proposal=list(map(len, f["boxes"])) if f["logged"] else None,
            contact=any(x["t"] <= t for x in audit["contacts"].values()),
        )
        shoulder = sim / "shoulder" / f"{t}.jpg"
        if shoulder.exists():
            row["shoulder"] = base64.b64encode(shoulder.read_bytes()).decode("ascii")
        row["rgb"] = [
            base64.b64encode((folder / f"{t}-{j}.jpg").read_bytes()).decode("ascii")
            for j in range(2)
        ]
        for m in modes:
            hits = (neighbours.T @ masks[m][i].astype(float)) > 0
            assert abs(float(scored[t, m]["cover"]) - hits.mean()) < 1.0e-10
            b = boxes.get((t, m))
            row[m] = dict(
                cover=round(hits.mean() * 100, 1),
                hit="".join("1" if v else "0" for v in hits),
                n=int(b["matched25"]) if b else None,
                total=int(b["boxes"]) if b else None,
            )
        photos.append(row)
    return dict(
        trial=info["trial"],
        schedule=audit["screen"],
        dual=audit["dual_reach"],
        points=uv.round(5).tolist(),
        frames=photos,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    args = p.parse_args()
    keys = [
        f.parent.name
        for f in sorted((args.base / "predictions").glob("[0-9]*/record.json"))
        if int(f.parent.name) >= 4
    ]
    data = [read(args.base, k) for k in keys]
    page = Path(__file__).with_name("viewer.html").read_text()
    path = args.base / "review"
    path.mkdir(exist_ok=True)
    (path / "OpenArm_Occlusion.html").write_text(
        page.replace("/*PACK*/", json.dumps(data, separators=(",", ":")))
    )
