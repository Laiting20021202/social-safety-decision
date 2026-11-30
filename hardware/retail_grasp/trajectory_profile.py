"""Time-parameterized, monotone quintic Hermite paths for both arms and the finger."""
import numpy as np
from scipy.interpolate import BPoly


class Profile:
    def __init__(self, start, targets, arm_speed, finger_speed):
        poses = np.array((tuple(start), *targets), dtype=float)
        delta = np.diff(poses, axis=0)
        speed = np.array([arm_speed] * (len(start)-1) + [finger_speed])
        # Peak speed of a zero-boundary minimum-jerk segment is 15/8 times
        # its mean. At least 0.45 s also bounds acceleration on small corrections.
        durations = np.maximum(.45, 1.875 * np.max(np.abs(delta) / speed, axis=1))
        self.knots = np.r_[0., np.cumsum(durations)]
        self.duration = float(self.knots[-1])
        slopes = delta / durations[:, None]
        velocities = np.zeros_like(poses)
        for i in range(1, len(poses) - 1):
            left, right = slopes[i-1], slopes[i]
            velocities[i] = np.where(left * right > 0,
                                     np.sign(left) * np.minimum(np.abs(left), np.abs(right)), 0.)
        # Same velocity and acceleration on each side of every internal knot.
        derivatives = [[q, v, np.zeros_like(q)] for q, v in zip(poses, velocities)]
        self.curve = BPoly.from_derivatives(self.knots, derivatives)
        self.velocity = self.curve.derivative()
        self.acceleration = self.velocity.derivative()

    def sample(self, t):
        t = float(np.clip(t, 0., self.duration))
        return self.curve(t), self.velocity(t), self.acceleration(t)

    def window(self, elapsed):
        # Keep the first commanded sample in the recent past on the shared clock.
        # The JTC can sample the same polynomial across replacements.
        start = max(0., elapsed - .08)
        end = min(self.duration, elapsed + .40)
        times = [start, *(k for k in self.knots[1:-1] if start < k < end)]
        if end > start:
            times.append(end)
        points = [(t, *self.sample(t)) for t in times]
        if end < self.duration:
            # On loss of updates, decelerate to a nearby point and stay there.
            brake = .24
            if self.duration - end < brake:
                points.append((self.duration, *self.sample(self.duration)))
            else:
                q = self.curve(end + brake/2.)
                points.append((end + brake, q, np.zeros_like(q), np.zeros_like(q)))
        return points, end
