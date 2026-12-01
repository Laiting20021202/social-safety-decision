"""Estimate a view-to-pinch offset on whole training episodes and report independent errors."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from observation import detect_seal
from train import episode, json_save


def samples(episode_data, T, expected, delta):
    rows = episode_data["rows"]
    folder = episode_data["folder"]
    K = np.array(json.loads((folder / "camera.json").read_text())["left"]["k"]).reshape(
        3, 3
    )
    results = []
    for a, b in episode_data["events"]:
        # Inspect observations strictly before the closing timestamp, while the packet is presented.
        estimates = []
        for i in range(max(0, a - 14), max(0, a - 2), 2):
            v = rows[i]["views"]["left"]
            rgb = cv2.imread(str(folder / v["rgb"]))
            image = cv2.imread(str(folder / v["depth"]), cv2.IMREAD_UNCHANGED)
            obs = detect_seal(
                rgb, image * 0.001, K, T, expected, np.array([0.065, 0.093, 0.057])
            )
            if obs is not None:
                estimates.append(obs.base_xyz)
        result = dict(
            bag=len(results) + 1,
            observations=len(estimates),
            tip=episode_data["xyz"][a].tolist(),
        )
        if len(estimates) >= 3:
            pick = np.median(estimates, axis=0)
            result["seal"] = pick.tolist()
            result["within_window_scatter_m"] = float(
                np.median(np.linalg.norm(np.array(estimates) - pick, axis=1))
            )
            if delta is not None:
                result["error_mm"] = float(
                    1000 * np.linalg.norm(pick + delta - episode_data["xyz"][a])
                )
        results.append(result)
    return results


def fit(sessions, fixture, out):
    training = [episode(s) for s in sessions[:-1]]
    held = episode(sessions[-1])
    f = json.loads(fixture.read_text())
    T = np.array(f["left_base_from_optical"])
    # Start within the operator's recorded pickup area. The seal is on the +Y end.
    prior = np.median(
        [ep["xyz"][a] for ep in training for a, _ in ep["events"]], axis=0
    ) + [0.009, 0.053, 0.005]
    train = [r for ep in training for r in samples(ep, T, prior, None)]
    detected = [r for r in train if "seal" in r]
    if len(detected) < 5:
        raise ValueError("Insufficient visible red seals in training")
    offset = np.median([np.array(r["tip"]) - r["seal"] for r in detected], axis=0)
    val = samples(held, T, prior, offset)
    json_save(
        out,
        dict(
            expected_seal_m=prior.tolist(),
            seal_to_demonstrated_pinch_m=offset.tolist(),
            train_detected=len(detected),
            train_total=len(train),
            heldout_session=held["name"],
            heldout=val,
            units="Robot-base metres, mm for held-out errors. Acquisition around the demonstrated close time.",
        ),
    )
    print([(r["observations"], round(r.get("error_mm", -1), 1)) for r in val])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("sessions", type=Path, nargs="+")
    a = p.parse_args()
    fit(a.sessions, a.fixture, a.out)
