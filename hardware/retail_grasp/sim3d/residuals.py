"""Replay measured tracking residuals as a disturbance, without motor IO."""

import json

import numpy as np


def read_residuals(source):
    result = {}
    for phase, stage in (
        ("approach", "bag1/right_approach"),
        ("carry", "bag1/carry_to_shelf"),
    ):
        rows = []
        with source.open() as stream:
            for line in stream:
                s = json.loads(line)
                if s["stage"] == stage and s["side"] == "right":
                    if s["names"] != [f"openarm_right_joint{i}" for i in range(1, 8)]:
                        raise ValueError("Mismatched residual joints")
                    rows.append([s["t"], *np.subtract(s["q"], s["q_ref"])])
        values = np.asarray(rows)
        if (
            len(values) < 2
            or not np.isfinite(values).all()
            or (np.diff(values[:, 0]) <= 0).any()
        ):
            raise ValueError(f"Invalid recorded phase {stage}")
        values[:, 0] = (values[:, 0] - values[0, 0]) / (values[-1, 0] - values[0, 0])
        result[phase] = values
    return result


def install(lab, trial, timings, source):
    measured = read_residuals(source)
    original = lab.drive_targets

    def targets(requested, right, fingers, condition, phase, elapsed, *rest):
        issued = original(requested, right, fingers, condition, phase, elapsed, *rest)
        if phase in measured and phase in timings:
            u = min(1.0, elapsed / timings[phase]["command_s"])
            rows = measured[phase]
            error = np.array([np.interp(u, rows[:, 0], r) for r in rows[:, 1:].T])
            # Blend perturbations in/out instead of jumping at phase transitions.
            issued[right] += error * min(1.0, u / 0.05, (1 - u) / 0.05)
        return issued

    lab.drive_targets = targets
    return {phase: float(np.max(abs(x[:, 1:]))) for phase, x in measured.items()}
