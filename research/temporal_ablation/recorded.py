"""Check offline hand-box emissions against the actual logged Thor outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import visits


def compare(root, base):
    rows = []
    for n, bag, _, _ in visits(root):
        if n >= 100:
            continue
        pred = base / "dense/predictions" / f"{n:03d}" / "record.json"
        if not pred.exists():
            continue
        seq = {r["t"]: r for r in json.loads(pred.read_text()) if not r["warm"]}
        used = set()
        for line in (bag.parent / "evidence/rviz.log").open():
            if not line.startswith("{") or '"event": "hand_inference"' not in line:
                continue
            r = json.loads(line)
            t = r["stamps"][0]
            if t not in seq:
                continue
            assert t not in used and t == r["stamps"][1]
            used.add(t)
            saved = r["boxes_m"]
            live = seq[t]["on"]["boxes"]
            distance = None
            if len(saved) == len(live) == 1:
                difference = np.subtract(saved[0], live[0])
                distance = 1000 * np.linalg.norm(difference.mean(axis=0))
            rows.append(
                dict(
                    attempt=n,
                    time_ns=t,
                    logged_boxes=len(saved),
                    replay_boxes=len(live),
                    emission_agrees=int(bool(saved) == bool(live)),
                    live_failure=int(bool(r.get("failure"))),
                    single_box_center_mm=distance,
                )
            )
    df = pd.DataFrame(rows)
    return df


def main(root, base):
    df = compare(root, base)
    assert len(df) == 4506 and df.attempt.nunique() == 80
    out = base / "analysis"
    df.to_csv(out / "logged_output_check.csv", index=False)
    values = df.single_box_center_mm.dropna()
    counts = dict(
        logged_proposals=len(df),
        live_failures=int(df.live_failure.sum()),
        emission_agreements=int(df.emission_agrees.sum()),
        common_single_boxes=len(values),
        median_center_mm=float(values.median()),
        p95_center_mm=float(values.quantile(0.95)),
    )
    (out / "logged_output_check.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    main(a.root, a.base)
