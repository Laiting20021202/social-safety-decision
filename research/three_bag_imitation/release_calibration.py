"""Fit the lateral release correction from free-body stocking trials."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def film_features(index, tool, center, film, rear_normal):
    # Quantities available above the shelf, before the packet touches its support.
    return np.array(
        [
            float(index),
            100 * (center[0] - tool[0]),
            100 * (center[1] - tool[1]),
            10 * film[1, 0],
            10 * film[0, 2],
            10 * film[1, 2],
            10 * rear_normal[2],
        ]
    )


def release_bias(model, features):
    z = (features - model["mean"]) / model["scale"]
    # Bound extrapolation using only the observed training range.
    mm = model["offset_mm"] + np.asarray(model["weights_mm"]) @ np.clip(z, -2.5, 2.5)
    return float(np.clip(mm, -13.0, 13.0) * 0.001)


def samples(report, applied=None, digest=None):
    data = json.loads(report.read_text())
    if digest and data.get('inputs', {}).get('release_calibration_sha256') != digest:
        raise ValueError(f'{report} used a different release calibration')
    trace = json.loads(report.with_name(report.stem + "-trace.json").read_text())
    for i, bag in enumerate(data["bag_results"]):
        checks = bag["checks"]
        if not all(
            checks[k]
            for k in ["pinch", "lift", "bottom", "stable", "facing", "deck_load"]
        ):
            continue
        row = next(
            (
                ph
                for ph in data["phases"]
                if ph["bag"] == i + 1 and ph["phase"] == "carry"
            ),
            None,
        )
        if row is None:
            continue
        rec = next(r for r in reversed(trace) if r[1:3] == [i, "carry"])

        def transform(j):
            v = np.array(rec[4][j])
            return v[:3], Rotation.from_quat(v[[4, 5, 6, 3]]).as_matrix()

        center, film = transform(i)
        normal = np.array([1.0, 0.0, 0.0]) if not i else transform(i - 1)[1][:, 0]
        x = film_features(i, np.asarray(row["tip_m"]), center, film, normal)
        y = data['supply_events'][i].get('commanded_slot_y_m')
        if y is None:
            # Older recordings predate the explicit row datum. For the installed
            # rollout replay its registration; early training captures used the
            # small opposite-direction trim relative to the nominal -0.135 m row.
            prior = [transform(j)[0] for j in range(i)]
            installed = hashlib.sha256(Path(__file__).with_name('rollout.py').read_bytes()).hexdigest()
            if data.get('inputs', {}).get('rollout_sha256') == installed:
                from rollout import Target, observed_slot
                nominal = Target(np.array([0., -.135, 0.]), np.eye(3))
                y = observed_slot(nominal, prior).centre[1]
            else:
                y = -.135
                if prior:
                    y -= np.clip(np.mean(np.asarray(prior)[:, 1]) - y, -.003, .003)
        # The previous controller subtracted its estimate before opening. Add it
        # back to measured residuals to learn the total displacement.
        previous = release_bias(applied, x) if applied is not None else 0.
        yield data["seed"], x, (bag["center_m"][1] - y + previous) * 1000.0


def fit(records, penalty=12.0):
    _, X, Y = zip(*records)
    X = np.stack(X)
    Y = np.asarray(Y)
    mean = X.mean(0)
    scale = np.maximum(X.std(0), 0.10)
    X = (X - mean) / scale
    offset = np.median(Y)
    weights = np.linalg.solve(
        X.T @ X + penalty * np.eye(X.shape[1]), X.T @ (Y - offset)
    )
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        offset_mm=float(offset),
        weights_mm=weights.tolist(),
    )


def calibrate(rows):
    seeds = sorted({i for i, x, y in rows})
    if len(seeds) < 5:
        raise ValueError("Need at least five independent geometric scenes")
    model = fit(rows)
    errors = []
    raw = []
    for seed in seeds:
        fold = fit([r for r in rows if r[0] != seed])
        for i, x, y in rows:
            if i == seed:
                raw.append(y)
                errors.append(y - 1000 * release_bias(fold, x))
    raw_rmse = float(np.sqrt(np.mean(np.square(raw))))
    fitted_rmse = float(np.sqrt(np.mean(np.square(errors))))
    mode = 'ridge'
    if fitted_rmse >= raw_rmse:
        # The lower grip changes the slip dynamics. Do not transfer a lateral
        # correction when unseen development scenes favour the unshifted target.
        model['offset_mm'] = 0.
        model['weights_mm'] = [0.] * len(model['weights_mm'])
        mode = 'no_lateral_bias'
    model.update(
        format=2, selected=mode,
        ridge_cross_scene_rmse_mm=fitted_rmse,
        simulation_training_seeds=seeds,
        training_transfers=len(rows),
        raw_cross_scene_rmse_mm=raw_rmse,
        corrected_cross_scene_rmse_mm=min(raw_rmse, fitted_rmse),
    )
    return model


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument(
        "--samples",
        type=Path,
        help="Replay previously measured features and final offsets",
    )
    cli.add_argument(
        "--save-samples", type=Path, help="Save measured features for this fit"
    )
    cli.add_argument("--applied-model", type=Path, help="Calibration applied in these raw rollouts")
    cli.add_argument("reports", type=Path, nargs="*")
    a = cli.parse_args()
    if bool(a.reports) == bool(a.samples):
        cli.error("Choose saved samples or raw trial reports")
    if a.samples:
        rows = [
            (r["seed"], np.array(r["hover_features"]), r["row_drift_mm"])
            for r in json.loads(a.samples.read_text())["transfers"]
        ]
    else:
        applied = json.loads(a.applied_model.read_text()) if a.applied_model else None
        digest = hashlib.sha256(a.applied_model.read_bytes()).hexdigest() if a.applied_model else None
        rows = [row for file in a.reports for row in samples(file, applied, digest)]
    if a.save_samples:
        data = dict(
            features=[
                "bag_zero_based",
                "held_dx_cm",
                "held_dy_cm",
                "film_normal_y_x10",
                "long_axis_x_x10",
                "long_axis_y_x10",
                "support_normal_z_x10",
            ],
            transfers=[
                dict(seed=seed, hover_features=x.tolist(), row_drift_mm=y)
                for seed, x, y in rows
            ],
        )
        a.save_samples.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    model = calibrate(rows)
    a.out.write_text(json.dumps(model, indent=2) + "\n")
    print(
        model["training_transfers"],
        model["raw_cross_scene_rmse_mm"],
        model["corrected_cross_scene_rmse_mm"],
    )
