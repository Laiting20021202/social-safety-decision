"""Evaluate the learned right-arm policy on captured poses. Writes joint references to a file."""

import argparse
import json
from pathlib import Path

import numpy as np

from policy import ARM, FINGER, Arm, Policy
from rollout import Target, observed_slot, phases, reference, targets, home_paths


def vector(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"Expected finite data with shape {shape}")
    return result


def rotation(value):
    matrix = vector(value, (3, 3))
    if (
        not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3)
        or abs(np.linalg.det(matrix) - 1.0) > 0.001
    ):
        raise ValueError("A measured frame needs a right-handed orthonormal rotation")
    return matrix


def infer(capture, model, arm, release_model):
    if capture["frame"] != "openarm_body_link0" or capture["packet"] not in (1, 2, 3):
        raise ValueError(
            "Expected one indexed packet measured in the OpenArm base frame"
        )
    q = vector(capture["right_q_rad"], (7,))
    if np.any(q < arm.lower) or np.any(q > arm.upper):
        raise ValueError("Encoder sample outside the site robot limits")
    source = Target(
        vector(capture["feed_center_m"], (3,)), rotation(capture["feed_rotation"])
    )
    fixture = capture["fixture"]
    _, slots = targets(fixture, np.zeros((3, 3)))
    previous_centers = capture.get("previous_centers_m", [])
    if len(previous_centers) != capture["packet"] - 1:
        raise ValueError("Need one measured center for each previously stocked packet")
    prior = [vector(center, (3,)) for center in previous_centers]
    slot = observed_slot(slots[capture["packet"] - 1], prior)
    sightings = iter(capture.get("shelf_observations", []))

    class AwaitingObservation(Exception):
        pass

    def observe(phase_name):
        sighting = next(sightings, None)
        if sighting is None:
            raise AwaitingObservation(phase_name)
        if sighting["phase"] != phase_name:
            raise ValueError(f"Expected a fresh observation at {phase_name}")
        shell = np.asarray(sighting["film_outline_m"], dtype=float)
        if (
            shell.ndim != 2
            or shell.shape[1] != 3
            or len(shell) < 12
            or not np.isfinite(shell).all()
        ):
            raise ValueError("Need a measured 3D outline including both ends and edges")
        normal = vector(sighting["rear_normal"], (3,))
        if abs(np.linalg.norm(normal) - 1.0) > 0.005 or normal[0] < 0.65:
            raise ValueError(
                "Shelf support plane is not observable in the facing direction"
            )
        return (
            shell,
            vector(sighting["film_center_m"], (3,)),
            rotation(sighting["film_rotation"]),
            normal,
            float(sighting["rear_plane_offset_m"]),
            float(fixture["deck_z_m"]),
            float(fixture["board_x_m"]),
        )

    packets = phases(
        model,
        arm,
        q,
        source,
        slot,
        capture["packet"] - 1,
        observe,
        release_model,
        measured_carry=capture.get("motion_policy","recorded") != "recorded", centered=capture.get("motion_policy") in ("centered","seam"), seam_retreat=capture.get("motion_policy")=="seam",
    )
    segments = []
    pending = None

    def append(name, path, opening, seconds):
        sample = reference(path)
        count = round(seconds * 30) + 1
        segments.append(
            dict(
                phase=name,
                duration_s=seconds,
                right_q_rad=[sample(t).tolist() for t in np.linspace(0.0, 1.0, count)],
                target_finger_m=opening,
            )
        )

    try:
        for name, path, opening, seconds in packets:
            append(name, path, opening, seconds)
        if capture["packet"] == 3:
            for name, path in zip(
                ["clear_before_home", "return_to_start"],
                home_paths(model, arm, path[-1]),
            ):
                append(name, path, opening, 2.5)
    except AwaitingObservation as error:
        pending = str(error)
    if next(sightings, None) is not None:
        raise ValueError("Unused or duplicate shelf observation")
    return dict(
        frame=capture["frame"],
        packet=capture["packet"],
        joint_names=ARM,
        finger_joint=FINGER,
        pending_observation=pending,
        segments=segments,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--observation", type=Path, required=True)
    cli.add_argument("--urdf", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--release-model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    result = infer(
        json.loads(a.observation.read_text()),
        Policy(a.model),
        Arm(a.urdf),
        json.loads(a.release_model.read_text()),
    )
    a.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(
        "Exported",
        len(result["segments"]),
        "phases; next observation",
        result["pending_observation"],
    )
