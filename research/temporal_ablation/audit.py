"""Verify input identity, cold starts and frame matching. No device or ROS access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import MODES, SEED, paired


def check(base):
    out = base / "analysis"
    inputs, cold, raw, common = {}, 0, 0, 0
    first = json.loads((base / "predictions/versions.json").read_text())
    assert first == json.loads((base / "dense/predictions/versions.json").read_text())
    manifest = []
    sampling = pd.read_csv(out / "sampling.csv")
    for cohort in ("sampled", "demo", "full"):
        root = base / "dense" if cohort == "full" else base
        for case in sampling[sampling.cohort == cohort].itertuples():
            n = case.attempt
            data = json.loads((root / "inputs" / f"{n:03d}" / "inputs.json").read_text())
            frames = data["frames"]
            assert data["trial"] == case.trial and len(frames) == case.warm + case.scored
            assert case.warm == 6
            if cohort != "sampled":
                assert case.scored == case.aligned
            dest = root / "predictions" / f"{n:03d}"
            record = json.loads((dest / "record.json").read_text())
            assert [r["t"] for r in record] == [f["t"] for f in frames]
            assert all(record[0][m] == record[0]["off"] for m in MODES)
            with np.load(dest / "outputs.npz") as z:
                for kind in ("_mem", "_class", "_pouch"):
                    a = z["off" + kind]
                    assert all(np.array_equal(a[0], z[m + kind][0]) for m in MODES)
                surface = z["surface"]
                assert np.array_equal(surface, z["off_mem"])
                assert np.array_equal(surface, z["features_mem"])
                cold += 1
                raw += len(surface)
                if cohort == "full":
                    with np.load(base / "predictions" / f"{n:03d}" / "outputs.npz") as other:
                        sequence = other["surface"]
                    matched = [j for j, f in enumerate(frames) if (n, f["t"]) in inputs]
                    assert np.array_equal(sequence, surface[matched])
                    with np.load(base / "predictions" / f"{n:03d}" / "outputs.npz") as other:
                        for key in ("off_class", "off_pouch"):
                            assert np.array_equal(other[key], z[key][matched])
                    common += len(matched) - case.warm
            for f in frames:
                key = n, f["t"]
                sha = hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()
                if cohort == "full" and key in inputs:
                    assert sha == inputs[key]
                if cohort == "sampled":
                    inputs[key] = sha
                manifest.append(
                    dict(
                        cohort=cohort,
                        attempt=n,
                        time_ns=f["t"],
                        warm=int(f["warm"]),
                        logged=int(f["logged"]),
                        chest_sha256=f["sha"][0],
                        wrist_sha256=f["sha"][1],
                        frame_sha256=sha,
                    )
                )
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    df = pd.read_csv(out / "exposures.csv")
    assert df.loc[df.visible, "hand_mesh_iou"].notna().all()
    assert (df.front_samples == 1485).all()
    assert (df.off_surface + df.support == df.surface_points).all()
    assert cold == 162 and common == 2480 and len(df) == 4 * (raw - 6 * cold)
    result = dict(
        cold_starts_identical=cold,
        raw_surfaces_identical=raw,
        dense_common_scored=common,
        frame_records=len(df),
        formal_trials=int(sampling.cohort.eq("full").sum()),
    )
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def obstruction_interaction(base):
    # Compare gains in high and low obstruction within the very same visits.
    out = base / "analysis"
    trials = pd.read_csv(out / "trials.csv")
    results = []
    for cohort in ("sampled", "full"):
        x = trials[trials.cohort == cohort]
        for field in ("front_recall", "equal_count_coverage", "close_coverage", "class_iou"):
            y = x[x.measure == field].set_index("attempt")
            strong = y[y.subset == "strong"][MODES]
            low = y[y.subset == "low"][MODES]
            d = (strong - low).dropna()
            result = paired(d, np.random.default_rng(SEED))
            results.append(dict(cohort=cohort, measure=field, **result))
    pd.DataFrame(results).to_csv(out / "obstruction_contrast.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    args = p.parse_args()
    check(args.base)
    obstruction_interaction(args.base)
