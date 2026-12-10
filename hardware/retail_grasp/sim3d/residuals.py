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


def install(lab, trial, timings, source, *, drive=None):
    measured = read_residuals(source)
    original = lab.drive_targets
    applied = {}

    def perturb(issued, right, phase, elapsed):
        if phase not in measured or phase not in timings:
            return
        u = np.clip(elapsed / timings[phase]["command_s"], 0., 1.)
        rows = measured[phase]
        error = np.array([np.interp(u, rows[:, 0], r) for r in rows[:, 1:].T])
        error *= min(1., u / .05, (1 - u) / .05)
        issued[right] += error
        applied[phase] = max(applied.get(phase, 0.), float(np.max(abs(error))))

    if drive is not None:
        # Inject on the plant side of the bridge, after receiving native JTC commands.
        phase, tick, elapsed = None, None, 0.

        def apply_residual(command):
            nonlocal phase, tick, elapsed
            if trial.phase != phase:
                phase = trial.phase
                elapsed = (trial.tick - trial.phase_start) / lab.HZ
            elif not drive.braking:
                elapsed += (trial.tick - tick) / lab.HZ
            tick = trial.tick
            perturb(command, slice(7, 14), phase, elapsed)

        drive.disturbance = apply_residual
    else:
        def targets(requested, right, fingers, condition, phase, elapsed, *rest):
            issued = original(requested, right, fingers, condition, phase, elapsed, *rest)
            perturb(issued, right, phase, elapsed)
            return issued

        lab.drive_targets = targets

    peaks = {phase: float(np.max(abs(x[:, 1:]))) for phase, x in measured.items()}
    return peaks, applied
