"""Simulation-only chunk conditioning on observed RGB, reconstruction and joint feedback."""
import os
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np


class GeometryExchange:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stream = uuid4().hex

    def predict(self, observations, *, pouch_cloud=False):
        key = self.stream + "-" + str(observations["tick"])
        request = self.directory / (key + ".request.npz")
        response = self.directory / (key + ".response.npz")
        temporary = self.directory / (key + ".tmp")
        with temporary.open("wb") as out:
            np.savez_compressed(out, **observations, stream=self.stream, include_pouch_cloud=pouch_cloud)
        os.replace(temporary, request)
        try:
            deadline = time.monotonic() + 90.
            while not response.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Temporal MASt3R observation timed out")
                time.sleep(.05)
            with np.load(response, allow_pickle=False) as result:
                if "error" in result and str(result["error"]):
                    raise RuntimeError(str(result["error"]))
                if int(result["tick"]) != observations["tick"] or str(result["stream"]) != self.stream:
                    raise ValueError("Temporal MASt3R returned a different observation")
                grid = np.asarray(result["geometry"], dtype=np.float32)
                if pouch_cloud:
                    points = np.asarray(result["pouch_xyz_m"], dtype=np.float32)
                    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                        raise ValueError("Invalid base-frame temporal pouch cloud")
            if grid.shape != (2,4,4,4) or not np.isfinite(grid).all():
                raise ValueError("Temporal MASt3R did not return a valid occupancy grid")
            return (grid, points) if pouch_cloud else grid
        finally:
            request.unlink(missing_ok=True)
            response.unlink(missing_ok=True)


def chunk_progress(fraction, clock="quintic"):
    """Integrated phase clock. Matched through-velocities at two feedback boundaries."""
    from policy import smooth
    t = np.clip(fraction, 0., 1.)
    if clock == "quintic":
        return smooth(t)
    if clock == "cruise":
        return t
    if clock not in ("enter", "exit"):
        raise ValueError(f"Unknown chunk clock {clock}")
    x = t if clock == "enter" else 1.-t
    # p(0)=p'(0)=p''(0)=0, p(1)=p'(1)=1, p''(1)=0.
    position = x**3 * (6. + x * (-8. + 3.*x))
    return position if clock == "enter" else 1.-position


def project_chunk(path, measured, prediction, remaining_seconds, lower, upper, trust_radius=.04, clock="quintic"):
    """Project future arm targets onto their matching times in the nominal chunk.

    The reference travels its arc with the simulator's minimum-jerk clock. All
    intermediate nominal corners survive. The planner can subsequently retime the
    accepted path. Gripper displacements belong to the separate contact controller.
    """
    from policy import smooth
    from multimodal_policy import HORIZON, PERIOD
    if not np.isfinite(trust_radius) or not 0 < trust_radius <= .04:
        raise ValueError("The proposal trust radius must lie in (0, 0.04] rad")
    path = np.array(path, dtype=np.float64, copy=True)
    measured = np.asarray(measured, dtype=np.float64)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or measured.shape != (8,)
            or np.shape(prediction) != (HORIZON, 8) or not np.isfinite(prediction).all()
            or not np.isfinite(remaining_seconds) or remaining_seconds <= 0
            or not np.isfinite(path).all() or not np.isfinite(measured).all()):
        raise ValueError("Invalid measured chunk, joint proposal or scheduled duration")
    path[0] = measured[:7]
    if np.any(path < lower - 1e-7) or np.any(path > upper + 1e-7):
        raise ValueError("Registered motion exceeds the configured joint limits")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] <= 1e-7:
        return path, np.zeros((0, 7)), np.empty(0), np.empty(0)
    # Duplicate waypoints have the same coordinate and arc location.
    arc = arc / arc[-1]
    keep = np.r_[True, np.diff(arc) > 1e-10]
    path, arc = path[keep], arc[keep]
    times = PERIOD*np.arange(1, HORIZON+1, dtype=float)
    times = times[times < remaining_seconds-1e-8]
    if not len(times):
        return path, np.zeros((0, 7)), times, times
    knots = chunk_progress(times/remaining_seconds, clock)
    nominal = np.column_stack([np.interp(knots, arc, axis) for axis in path.T])
    desired = measured[:7]+np.asarray(prediction)[:len(times), :7]-nominal
    # All seven arm residuals are radians. Use one step length for the vector,
    # preserving direction even when a model proposes a large correction.
    norm = np.linalg.norm(desired, axis=1)
    scales = np.minimum(1., trust_radius/np.maximum(norm, 1e-9))
    # Bound projection onto the feasible joint box. An outward component at a
    # joint stop cannot move, while other feasible joints can still correct.
    bounded = np.clip(desired*scales[:, None], lower-nominal, upper-nominal)
    # Time taper avoids correcting the initial measurement or the planned join.
    blend = smooth(times/.25) * smooth((remaining_seconds-times)/.35)
    applied = bounded * blend[:, None]
    # Return to the nominal within 0.45 s after the last predicted action.
    rejoin = chunk_progress(min(1., (times[-1]+.45)/remaining_seconds), clock)
    support = np.r_[0., knots, rejoin]
    offsets = np.vstack([np.zeros(7), applied, np.zeros(7)])
    samples = np.unique(np.r_[arc, support, 1.])
    reference = np.column_stack([np.interp(samples, arc, axis) for axis in path.T])
    correction = np.column_stack([np.interp(samples, support, axis) for axis in offsets.T])
    # An original corner between prediction anchors can have less joint room.
    result = reference + np.clip(correction, lower-reference, upper-reference)
    result[0], result[-1] = path[0], path[-1]
    return result, applied, scales, times


def predict_knots(predictor, observation, grid, measured, effort, path, phase, progress, arm,
                  remaining_seconds, contact=None, clock="quintic"):
    rgb = np.stack([cv2.resize(observation[k], (32, 24), interpolation=cv2.INTER_AREA)
                    for k in ("chest_rgb", "left_rgb")])
    prediction = predictor.predict(rgb, grid, measured, effort, phase, progress)
    if contact is None:
        contact_result = dict(available=False, applied=False, trust_ratio=1., reason="no_measured_pad_load")
    else:
        from contact_head import ContactHead
        contact_result = ContactHead(predictor.weights_dir/"contact-head.json").estimate(contact)
    target, applied, scales, times = project_chunk(path, measured, prediction, remaining_seconds,
                        arm.lower, arm.upper, trust_radius=.04*contact_result["trust_ratio"], clock=clock)
    entry = dict(raw_delta_rad=prediction[-1, :7].tolist(),
                 applied_delta_rad=applied[-1].tolist() if len(applied) else [0.]*7,
                 predicted_times_s=times.tolist(), trust_scales=scales.tolist(), contact_head=contact_result,
                 chunk_duration_s=float(remaining_seconds), clock=clock, projection="time_aligned_joint_norm",
                 measured_effort=effort.tolist()[:7], geometry_occupancy=float(np.sum(grid)))
    return target, entry
