"""Synchronized C² quintics with joint-wise velocity, acceleration and jerk limits."""
import numpy as np
from scipy.interpolate import BPoly

ARM_SPEED, ARM_ACCEL, ARM_JERK = .035, .014, .025  # rad and seconds
FINGER_SPEED, FINGER_ACCEL, FINGER_JERK = .005, .010, .035  # metres and seconds
HORIZON, BRAKE = .32, .36


def segment_bounds(curve):
    # Each segment lies inside the convex hull of its Bernstein coefficients.
    # Subdivision tightens that bound without relying on a sampling interval.
    c = curve.c
    for _ in range(3):
        rows = [c]
        while len(rows[-1]) > 1:
            prev = rows[-1]
            rows.append((prev[:-1] + prev[1:]) * .5)
        left = np.stack([r[0] for r in rows])
        right = np.stack([r[-1] for r in reversed(rows)])
        c = np.stack((left, right), axis=2).reshape(c.shape[0], -1, c.shape[-1])
    return np.max(abs(c).reshape(c.shape[0], len(curve.x)-1, 8, c.shape[-1]), axis=(0, 2))


def derivative_bound(curve):
    return segment_bounds(curve).max(axis=0)


class Profile:
    def __init__(self, start, targets, arm_speed=ARM_SPEED, finger_speed=FINGER_SPEED, rate=1.):
        poses = np.asarray((tuple(start), *targets), dtype=float)
        delta = np.diff(poses, axis=0)
        limits = [np.r_[np.full(len(start)-1, arm), finger]
                  for arm, finger in ((arm_speed, finger_speed), (ARM_ACCEL, FINGER_ACCEL),
                                      (ARM_JERK, FINGER_JERK))]
        # Through-knots retain their velocity. Only lengthen intervals whose
        # actual quintic derivatives exceed a limit, including stops and reversals.
        durations = np.maximum(.55, np.max(abs(delta) / limits[0], axis=1))
        for _ in range(6):
            slopes = delta / durations[:, None]
            v = np.zeros_like(poses)
            before, after = slopes[:-1], slopes[1:]
            v[1:-1] = np.where(before * after > 0., np.sign(before) * np.minimum(abs(before), abs(after)), 0.)
            times = np.r_[0., np.cumsum(durations)]
            curve = BPoly.from_derivatives(times, [[q, u, np.zeros_like(q)] for q, u in zip(poses, v)])
            stretch = np.maximum.reduce([np.ones_like(durations), *(
                np.max(segment_bounds(curve.derivative(i)) / bound, axis=1) ** (1/i)
                for i, bound in enumerate(limits, 1))])
            if stretch.max() < 1.00001:
                break
            durations *= stretch
        # A final uniform stretch also covers adjacent-interval coupling.
        self.knots = times * (stretch.max()/rate)
        self.duration = float(self.knots[-1])
        self.curve = BPoly(curve.c, self.knots)
        self.velocity = self.curve.derivative()
        self.acceleration = self.velocity.derivative()

    def sample(self, t):
        t = float(np.clip(t, 0., self.duration))
        return self.curve(t), self.velocity(t), self.acceleration(t)

    def window(self, elapsed):
        start = max(0., elapsed - .08)
        end = min(self.duration, elapsed + HORIZON)
        near_finish = self.duration - end <= BRAKE/2
        until = self.duration if near_finish else end
        times = [start, *(k for k in self.knots[1:-1] if start < k < until), until]
        points = [(t, *self.sample(t)) for t in times]
        if not near_finish:
            q = self.curve(end + BRAKE/2)
            points.append((end + BRAKE, q, np.zeros_like(q), np.zeros_like(q)))
        return points, until
