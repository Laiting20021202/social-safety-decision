"""Bounded position compensation for measured OpenArm tracking lag (radians)."""
from math import copysign

ARM_TOL = .030
PAUSE_LEAD = .066
MAX_LEAD = .105
TRIM_STEP = .020
MIN_RESPONSE = .002
TRANSIT_RATE = .75


class TrackingProgress:
    """Check whether a joint with a moderate tracking error still follows its reference."""
    def __init__(self, pause_lead=PAUSE_LEAD, *, following_shoulder=False):
        self.following_shoulder = following_shoulder
        self.pause_lead = pause_lead
        self.start = None

    def lagging(self, stamp, measured, desired):
        index = max(range(len(measured)), key=lambda i: abs(desired[i] - measured[i]))
        delta = desired[index] - measured[index]
        error = abs(delta)
        if error <= self.pause_lead:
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
        shoulder = self.following_shoulder and index == 8 and error < .078
        required = MIN_RESPONSE
        if shoulder:
            from route import ENCODER_TICK
            requested = direction * (desired[index] - origin) - first_error
            # A slow command can advance less than .002 rad in 120 ms.
            # Still require positive measured motion, even on a one-tick move.
            if requested > 0:
                required = min(required, max(ENCODER_TICK - 1e-10, .5 * requested))
        if elapsed >= .12 and (progress < required or error - first_error >= .012):
            return True
        # On an empty right-arm stream, allow a steady shoulder offset only
        # while fresh measurements show the joint is still following. Restart
        # the response check frequently so old progress cannot hide a stall.
        if shoulder and elapsed >= .12:
            self.start = stamp, index, direction, measured[index], error
            return False
        return elapsed >= .50 and error >= first_error - .004


class TransitLag:
    """Detect a moderate lag on an axis that is still following the reference."""

    def __init__(self):
        self.last = None
        self.motion = None
        self.since = None

    def update(self, stamp, actual, reference, speed, reference_speed):
        if self.last is not None and stamp <= self.last:
            return None
        separate = self.last is None or stamp - self.last > 120_000_000
        self.last = stamp
        candidates = []
        for index, (q, target, v, want_v) in enumerate(
            zip(actual, reference, speed, reference_speed, strict=True)
        ):
            delta = target - q
            direction = copysign(1., delta)
            if ARM_TOL < abs(delta) < PAUSE_LEAD and direction * v >= .01 and direction * want_v >= .02:
                candidates.append((abs(delta), index, direction))
        if not candidates:
            self.motion = None
            return None
        error, index, direction = max(candidates)
        motion = index, direction
        if separate or motion != self.motion:
            self.motion, self.since = motion, stamp
        if stamp - self.since >= 100_000_000:
            return index, error
        return None


class EndpointCorrection:
    """Require a measured response from each joint before adding another offset."""
    def __init__(self):
        self.last = {}

    def step(self, target, actual, prior, limits, precision=False, *, tolerance=None):
        after = list(prior)
        for i, (want, measured, (lower, upper)) in enumerate(zip(target[:-1], actual, limits)):
            err = want - measured
            threshold = tolerance if tolerance is not None else (.004 if precision and i >= 7 else .016)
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


def tool_tolerance(precision):
    """Endpoint limits in metres and radians. Transit detection uses a wider band."""
    return (.004, .03491) if precision == 'seat' else (.007, .05236)


class ToolProgress:
    """Compare the encoder-derived TCP with the untrimmed moving target."""
    def __init__(self, phase):
        self.precision = 'seat' if phase == 'seat_on_shelf' else 'pickup'
        self.last_stamp = None
        self.next_sample = 0.
        self.since = None
        self.count = 0
        self.trigger = None

    def drifting(self, now, stamp, tip, actual, desired):
        from kinematics import tip_error

        if now < self.next_sample or (self.last_stamp is not None and stamp <= self.last_stamp):
            return False
        self.last_stamp = stamp
        self.next_sample = now + .04
        distance, angle = tip_error(tip(actual), tip(desired))
        dist_tol, angle_tol = tool_tolerance(self.precision)
        score = max(distance / dist_tol, angle / angle_tol)
        if score <= 2.:
            self.since = None
            self.count = 0
            return False
        # Let a transient error shrink. Persistent drift is corrected only
        # after both native controllers finish the current braking window.
        if self.since is None or score < self.baseline * .9:
            self.since, self.baseline, self.count = now, score, 1
            return False
        self.count += 1
        if self.count < 3 or now - self.since < .25:
            return False
        self.trigger = distance, angle
        return True
