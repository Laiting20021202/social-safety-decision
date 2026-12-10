"""Contact evidence from the right DM4310 shaft and single-finger displacement."""
import math
from statistics import median

from grip_response import GripResponse

# Widths are per finger. The simulated pouch measured about 25–28 mm at grasp.
MIN_WIDTH, MAX_WIDTH = .008, .038
PRELOAD = .0025
# Shaft feedback from the same right DM4310: the missed pickup held at 0.15 Nm,
# the independently observed loaded pouch at 0.65 Nm and 5.83 mm per finger.
FIRM_LEAD = .0056
FIRM_SHAFT = .50
MAX_CLOSING_SHAFT = .75
CLOSE_SPEED = .0035
TAKEUP_BUDGET = .0045   # per finger, shared with supervised recovery for the entire packet
TAKEUP_SPEED = .0008
MIN_ADJUST_SHAFT = .40  # below this, brake and verify the pouch instead of tightening
LOAD_BAND = .045        # hysteresis below the observed pickup effort, Nm
LOAD_SETTLE = .40       # verify a stationary, loaded finger at the final issued width
CONTACT_TORQUE = .12  # Nm above open baseline, in the positive (closing) shaft direction


def retained_width(width, expected, command):
    """Encoder evidence only. The physical drive must also pass the effort checks."""
    return abs(width - expected) <= .003 and width - command >= .0006


class GripContactLost(RuntimeError):
    """A sustained change in width, deflection or shaft effort during transport."""


class Grip:
    def __init__(self, baseline, min_width=MIN_WIDTH, *, closing_from=None):
        self.closing_from = closing_from
        self.min_width = min_width
        self.baseline = median(baseline)
        self.since = self.anchor = self.width = self.hold = self.lost = None
        self.last_stamp = -math.inf
        self.load_target = self.low_since = self.adjusting_since = None
        self.pickup_command = self.settling = None
        self.response = GripResponse() if closing_from is not None else None

    def acquire(self, sample, command):
        stamp, width, torque = sample
        if stamp <= self.last_stamp:
            return False
        if stamp - self.last_stamp > .25:
            self.since = self.anchor = None
        self.last_stamp = stamp
        loaded = (self.min_width <= width <= MAX_WIDTH and width - command >= .0015
                  and torque - self.baseline >= CONTACT_TORQUE)
        if self.closing_from is not None:
            if not math.isfinite(torque) or torque > MAX_CLOSING_SHAFT:
                raise RuntimeError(f'夾爪軸扭矩超限或無效，已保持。實測 {torque:.3f} Nm')
            loaded = (loaded and self.closing_from - width >= .003 and width - command >= .0035
                      and torque >= FIRM_SHAFT and torque - self.baseline >= .50)
        if not loaded:
            self.since = self.anchor = None
            return False
        if self.anchor is None or abs(width - self.anchor) > .00045:
            self.since, self.anchor = stamp, width
        if stamp - self.since < .40:
            return False
        self.width, self.hold = width, command
        self.pickup_command = command
        if self.closing_from is not None:
            # The new tip pads change the mechanics. Maintain this pouch's own
            # verified effort and avoid using a high contact transient as a goal.
            self.load_target = min(torque, .60)
        return True

    def check(self, sample, *, takeup_floor=None):
        stamp, width, torque = sample
        if stamp <= self.last_stamp:
            return None
        elapsed = stamp - self.last_stamp
        self.last_stamp = stamp
        if elapsed > .25:
            self.low_since = self.adjusting_since = self.settling = None
            if self.response is not None:
                self.response.history.clear()
        # Compare the measured change with the actual, bounded command travel.
        # A pouch compressing under take-up should retain loaded deflection.
        expected_width = self.width
        if self.load_target is not None:
            expected_width += self.hold - self.pickup_command
        retained = (retained_width(width, expected_width, self.hold)
                    and torque - self.baseline >= .055)
        if self.closing_from is not None:
            if not math.isfinite(torque) or torque > MAX_CLOSING_SHAFT:
                raise RuntimeError(f'夾爪軸扭矩超限或無效，已保持。實測 {torque:.3f} Nm')
            minimum = .28 if takeup_floor is None else MIN_ADJUST_SHAFT
            retained = (retained and self.min_width <= width <= MAX_WIDTH and torque >= minimum
                        and torque - self.baseline >= .35 and width - self.hold >= .002)
        if not retained:
            if self.response is not None:
                self.response.history.clear()
            self.low_since = self.adjusting_since = self.settling = None
            if self.lost is None:
                self.lost = stamp
            elif stamp - self.lost >= .22:
                raise GripContactLost('package contact lost during transport; holding the last short target')
            return None
        self.lost = None
        if takeup_floor is None or self.load_target is None or (torque >= self.load_target and self.settling is None):
            self.low_since = self.adjusting_since = self.settling = None
            return None

        deficit_m = (self.load_target - torque) / self.response.stiffness
        early = self.response.anticipates_loss(stamp, width - self.hold, deficit_m,
                                               LOAD_BAND / self.response.stiffness)
        if self.adjusting_since is None:
            if torque >= self.load_target - LOAD_BAND and not early:
                self.low_since = None
                return None
            if self.low_since is None:
                self.low_since = stamp
            if stamp - self.low_since < .16:
                return None
            self.adjusting_since = stamp
        adjusting_for = stamp - self.adjusting_since
        if adjusting_for >= 2.5:
            # End commanded take-up on time. A compliant pouch may settle
            # within the existing load band without returning to the exact peak.
            if (adjusting_for <= 2.5 + .65 and torque >= self.load_target - LOAD_BAND
                    and width - self.hold >= .0035):
                if self.settling is None or abs(width - self.settling[1]) > .00045:
                    self.settling = stamp, width
                if stamp - self.settling[0] >= LOAD_SETTLE:
                    self.low_since = self.adjusting_since = self.settling = None
                return None
            raise GripContactLost('bounded take-up did not restore the measured pickup load')
        candidate = max(takeup_floor, width - FIRM_LEAD, self.hold - min(TAKEUP_SPEED * min(.04, elapsed), max(0., deficit_m)))
        return candidate if candidate < self.hold else None


class PositionGrip:
    """Witness obstruction from real finger displacement in ROS position feedback."""

    def __init__(self, opening):
        self.opening = opening
        self.since = self.anchor = self.width = self.hold = self.lost = None
        self.adjusting_since = self.load_target = None

    def acquire(self, sample, command):
        stamp, width, _ = sample
        if not (.0045 <= width <= MAX_WIDTH and self.opening - width >= .003
                and width - command >= .0035):
            self.since = self.anchor = None
            return False
        if self.anchor is None or abs(width - self.anchor) > .00045:
            self.since, self.anchor = stamp, width
        if stamp - self.since < .40:
            return False
        self.width, self.hold = width, command
        return True

    def check(self, sample, *, takeup_floor=None):
        if not retained_width(sample[1], self.width, self.hold):
            raise GripContactLost("Measured finger width no longer supports the grasp")
