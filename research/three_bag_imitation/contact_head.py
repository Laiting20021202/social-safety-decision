"""Estimate next-phase pouch radial drift from simulated bilateral load and aperture.

This auxiliary ridge head has its own simulation-only training data. Pressure
per unit area is not observable from the reports. Missing or out-of-range force
measurements leave the learned arm proposal at its original trust radius.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

TRAIN_SEEDS = (21, 22, 23, 437, 871)
FIELDS = ("after_lift", "mean_jaw_mm", "jaw_asymmetry_mm", "lift_baseline_n",
          "filtered_min_normal_n", "baseline_minus_load_n")


def inputs(phase_name, jaws_m, reference_n, filtered_n):
    jaws = np.asarray(jaws_m, dtype=float)
    if phase_name not in ("lift", "carry") or jaws.shape != (2,):
        raise ValueError("Expected two measured jaw apertures at lift or carry exit")
    v = np.array([phase_name=="lift", 1000*jaws.mean(), 1000*abs(jaws[1]-jaws[0]),
                  reference_n, filtered_n, reference_n-filtered_n], dtype=float)
    if not np.isfinite(v).all() or np.any(jaws < 0.) or min(reference_n, filtered_n) < 0:
        raise ValueError("Incomplete or invalid bilateral load observation")
    return v


def archive_rows(directories):
    rows, sources = [], []
    for directory in directories:
        for f in sorted(directory.glob("seed-*.json*")):
            filename = f.name.removesuffix(".gz").removesuffix(".json")
            if not filename.removeprefix("seed-").isdigit():
                continue
            raw = gzip.decompress(f.read_bytes()) if f.suffix==".gz" else f.read_bytes()
            d = json.loads(raw)
            sid = f"{directory.name}/{filename}"
            sources.append(dict(id=sid, sha256=hashlib.sha256(raw).hexdigest(), seed=d["seed"]))
            for a,b in zip(d["phases"], d["phases"][1:]):
                if (a["bag"] != b["bag"] or (a["phase"], b["phase"]) not in
                        (("lift", "carry"), ("carry", "align"))):
                    continue
                # The carry event persists the baseline defined by lift_loads.
                reference = (b if a["phase"]=="lift" else a).get("reference_normal_force_n")
                load = reference if a["phase"]=="lift" else a.get("filtered_normal_force_n")
                if reference is None or load is None or not a["dual_contacts"]:
                    continue
                v = inputs(a["phase"], np.array(a["finger_mm"])*.001, reference, load)
                radius = [np.linalg.norm(np.subtract(e["packet_m"],e["tip_m"])) for e in (a,b)]
                rows.append(dict(source=sid, seed=d["seed"], bag=a["bag"], inputs=v.tolist(),
                                 radial_drift_mm=float(abs(radius[1]-radius[0])*1000)))
    return dict(fields=FIELDS, sources=sources, rows=rows)


def fit(data):
    rows = data["rows"]
    x = np.array([r["inputs"] for r in rows])
    y = np.array([r["radial_drift_mm"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    train = np.isin(seeds, TRAIN_SEEDS)
    if not train.any() or train.all():
        raise ValueError("Development and held-out calibration seeds required")
    if any(seed > 70000 for seed in seeds):
        raise ValueError("Current policy-comparison scenes are excluded")
    metrics = {}
    for count in (3,6):
        xx = x[:, :count]
        mean, scale = xx[train].mean(0), np.maximum(.01, xx[train].std(0))
        design = np.column_stack([np.ones(len(xx)),(xx-mean)/scale])
        weights = np.linalg.solve(design[train].T@design[train]+np.diag([0.]+[12.]*count),
                                  design[train].T@y[train])
        err = np.maximum(0, design[~train]@weights)-y[~train]
        metrics["with_load" if count==6 else "aperture_only"] = dict(
            mae_mm=float(np.mean(np.abs(err))), rmse_mm=float(np.mean(err**2)**.5))
    return dict(format=1, fields=FIELDS, description="Filtered minimum normal force N and two measured apertures; next-phase pouch-to-tool radial distance change.",
                source="simulation_only", train_seeds=sorted(set(seeds[train].tolist())),
                heldout_seeds=sorted(set(seeds[~train].tolist())),
                train_count=int(train.sum()), heldout_count=int((~train).sum()), heldout=metrics,
                mean=mean.tolist(), scales=scale.tolist(), lower=x[train].min(0).tolist(),
                upper=x[train].max(0).tolist(), coefficients=weights.tolist())


class ContactHead:
    def __init__(self, path):
        self.model = json.loads(Path(path).read_text())
        if self.model["source"] != "simulation_only" or self.model["fields"] != list(FIELDS):
            raise ValueError("Incompatible simulated contact model")

    def estimate(self, observation):
        if observation is None:
            return dict(available=False, applied=False, trust_ratio=1., reason="no_measured_pad_load")
        v = inputs(**observation)
        lo, hi = np.array(self.model["lower"]), np.array(self.model["upper"])
        if np.any((v<lo-1e-6)|(v>hi+1e-6)):
            return dict(available=True, applied=False, trust_ratio=1.,
                        reason="outside_training_support", features=v.tolist())
        x = (v-self.model["mean"])/self.model["scales"]
        drift = max(0., float(np.r_[1.,x]@self.model["coefficients"]))
        # The existing 4 mm radial-change threshold provides the scale for
        # reducing a simulation proposal. An auxiliary estimate cannot expand it.
        return dict(available=True, applied=True, predicted_radial_drift_mm=drift,
                    trust_ratio=float(np.clip(1.-drift/4., .65, 1.)), features=v.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, nargs="+")
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.extract:
        data = archive_rows(args.extract)
        args.rows.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    else:
        data = json.loads(args.rows.read_text())
    model = fit(data)
    args.out.write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    print(model["train_count"], model["heldout_count"], model["heldout"])
