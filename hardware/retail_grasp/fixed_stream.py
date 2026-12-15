"""Continuously interpolate one checked, empty right-arm transit between gripper actions."""
import math

import numpy as np

from active.client import curve_samples
from trajectory_profile import ARM_ACCEL, ARM_JERK, ARM_SPEED, BRAKE, HORIZON, Profile, derivative_bound

UPDATE = .020
TURN = .055
SPEED = 1.5 * ARM_SPEED
RETURN_SPEED = 3 * ARM_SPEED


def through_points(poses):
    """Confine the interpolated turns to short spans either side of each joint waypoint."""
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        delta = b - a
        extent = max(abs(delta))
        if extent < 1e-8:
            raise ValueError("Repeated continuous waypoint")
        step = min(.35, TURN / extent) * delta
        if i:
            yield a + step
        if i + 2 < len(poses):
            yield b - step
        yield b


class RightTransit(Profile):
    """A fixed finger opening and a single time origin until the next measured stop."""

    def __init__(self, start, targets, limits, *, returning=False):
        poses = np.asarray([start, *targets], dtype=float)
        if (len(poses) < 3 or poses.shape[1:] != (15,) or not np.isfinite(poses).all()
                or np.any(poses[:, :7] != poses[0, :7]) or np.any(poses[:, -1] != poses[0, -1])):
            raise ValueError("Expected a right-only transit at constant opening")
        speed = RETURN_SPEED if returning else SPEED
        super().__init__(poses[0], list(through_points(poses)), arm_speed=speed, blend=True)
        if returning:
            self.brake = .230
        # Keep the previous maximum buffered angular travel, including the brake.
        self.horizon = min(HORIZON, ARM_SPEED * (HORIZON + BRAKE / 2) / speed - self.brake / 2)
        self.bounds = np.asarray(limits, dtype=float)
        self.check_bounds(self.curve.c)
        for order, bound in enumerate((speed, ARM_ACCEL, ARM_JERK), 1):
            if max(derivative_bound(self.curve.derivative(order))) > bound + 1e-8:
                raise ValueError("Continuous reference exceeds a derivative limit")

    def check_bounds(self, positions):
        lo, hi = self.bounds.T
        if (not np.isfinite(positions).all() or np.any(positions < lo) or np.any(positions > hi)):
            raise ValueError("Continuous path or braking tail exceeds a joint limit")

    def sample_batches(self):
        """Check the main spline and every publishable JTC quintic stop with MoveIt."""
        times = []
        points = np.asarray(curve_samples(self, times=times))
        yield np.asarray(times), points
        # Each possible update is on the same grid as the publisher. Reconstruct
        # the last quintic from its exact (position, velocity, acceleration) data.
        end = np.arange(math.ceil(self.duration / UPDATE)) * UPDATE + self.horizon
        end = end[self.duration - end > self.brake / 2]
        if not len(end):
            return
        q = self.curve(end)
        dv = self.velocity(end) * self.brake / 5
        da = self.acceleration(end) * self.brake ** 2 / 20
        stop = self.curve(end + self.brake / 2)
        controls = np.stack((q, q + dv, q + 2*dv + da, stop, stop, stop))
        self.check_bounds(controls)
        # The derivative's Bernstein hull bounds travel between adjacent samples.
        travel = np.max(np.sum(abs(5 * np.diff(controls, axis=0)), axis=-1), axis=0)
        steps = np.maximum(1, np.ceil(travel / .012).astype(int))
        for n in np.unique(steps):
            idx = steps == n
            for t in np.arange(1, n+1) / n:
                weights = [math.comb(5, j) * (1-t)**(5-j) * t**j for j in range(6)]
                pts = np.einsum('i,ijk->jk', weights, controls[:, idx])
                yield end[idx], pts


class StationaryLeft:
    """Reject drift immediately. Confirm a lone small speed excursion on fresh encoders."""

    def __init__(self, pose, finger):
        self.arm, self.finger = tuple(pose[:7]), finger
        self.pending = None

    def check(self, stamp, pose, velocity, finger):
        from fixed_motion import FINGER_TOL, SPEED_TOL
        from route import ENCODER_TICK, REST_ENCODER_BAND

        delta = np.abs(np.asarray(pose[:7]) - self.arm)
        speed = np.abs(velocity[:7])
        if not (delta.shape == speed.shape == (7,) and np.all(delta <= REST_ENCODER_BAND)
                and np.all(speed <= .045) and abs(finger - self.finger) <= FINGER_TOL):
            raise RuntimeError("Stationary left arm or finger moved")
        if np.all(speed <= SPEED_TOL):
            self.pending = None
            return
        if max(delta) > 2 * ENCODER_TICK or self.pending is not None and stamp != self.pending:
            raise RuntimeError("Left arm speed excursion persisted or accompanied displacement")
        self.pending = stamp
