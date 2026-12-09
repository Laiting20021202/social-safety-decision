"""Bounded position compensation for measured OpenArm tracking lag (radians)."""
from math import copysign

ARM_TOL = .030
PAUSE_LEAD = .066
MAX_LEAD = .105
TRIM_STEP = .020
MIN_RESPONSE = .002


class TrackingProgress:
    """Check whether a joint with a moderate tracking error still follows its reference."""
    def __init__(self):
        self.start = None

    def lagging(self, stamp, measured, desired):
        index = max(range(len(measured)), key=lambda i: abs(desired[i] - measured[i]))
        delta = desired[index] - measured[index]
        error = abs(delta)
        if error <= PAUSE_LEAD:
            self.start = None
            return False
        direction = copysign(1., delta)
        if self.start is None or self.start[1:3] != (index, direction):
            self.start = stamp, index, direction, measured[index], error
        since, _, _, origin, first_error = self.start
        elapsed = stamp - since
        if error >= MAX_LEAD:
            return True
        # Give responsive motion a short interval to catch up. A static offset
        # still enters the ordinary bounded correction after half a second.
        progress = direction * (measured[index] - origin)
        return (elapsed >= .12 and (progress < MIN_RESPONSE or error - first_error >= .012)
                or elapsed >= .50 and error >= first_error - .004)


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
