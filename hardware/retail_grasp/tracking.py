"""Bounded position compensation for measured OpenArm tracking lag (radians)."""
from math import copysign

ARM_TOL = .030
PAUSE_LEAD = .066
MAX_LEAD = .105
TRIM_STEP = .020
MIN_RESPONSE = .002


class EndpointCorrection:
    """Require a measured response from each joint before adding another offset."""
    def __init__(self):
        self.last = {}

    def step(self, target, actual, prior, limits, precision=False):
        after = list(prior)
        for i, (want, measured, (lower, upper)) in enumerate(zip(target[:-1], actual, limits)):
            err = want - measured
            threshold = .004 if precision and i >= 7 else .016
            if abs(err) <= threshold:
                continue
            direction = copysign(1., err)
            if i in self.last:
                previous, old_direction = self.last[i]
                if direction == old_direction and direction * (measured - previous) < MIN_RESPONSE:
                    continue
            # Clamp the physical command, including the accumulated trim, to
            # both the URDF range and the existing encoder-relative lead budget.
            nominal = want + prior[i]
            candidate = nominal + direction * min(TRIM_STEP, .82 * abs(err))
            lo = max(lower, measured - MAX_LEAD, want - MAX_LEAD)
            hi = min(upper, measured + MAX_LEAD, want + MAX_LEAD)
            if lo > hi:
                continue
            cmd = min(hi, max(lo, candidate))
            if direction * (cmd - nominal) < .001:
                continue
            self.last[i] = measured, direction
            after[i] = cmd - want
        return after
