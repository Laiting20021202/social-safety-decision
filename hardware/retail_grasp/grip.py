"""Contact evidence from the right DM4310 shaft and single-finger displacement."""
import math
from statistics import median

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
CONTACT_TORQUE = .12  # Nm above open baseline, in the positive (closing) shaft direction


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
            self.low_since = self.adjusting_since = None
        retained = (abs(width - self.width) <= .003 and width - self.hold >= .0006
                    and torque - self.baseline >= .055)
        if self.closing_from is not None:
            if not math.isfinite(torque) or torque > MAX_CLOSING_SHAFT:
                raise RuntimeError(f'夾爪軸扭矩超限或無效，已保持。實測 {torque:.3f} Nm')
            minimum = .28 if takeup_floor is None else MIN_ADJUST_SHAFT
            retained = (retained and self.min_width <= width <= MAX_WIDTH and torque >= minimum
                        and torque - self.baseline >= .35 and width - self.hold >= .002)
        if not retained:
            self.low_since = self.adjusting_since = None
            if self.lost is None:
                self.lost = stamp
            elif stamp - self.lost >= .22:
                raise GripContactLost('package contact lost during transport; holding the last short target')
            return None
        self.lost = None
        if takeup_floor is None or self.load_target is None or torque >= self.load_target:
            self.low_since = self.adjusting_since = None
            return None

        if self.adjusting_since is None:
            if torque >= self.load_target - LOAD_BAND:
                self.low_since = None
                return None
            if self.low_since is None:
                self.low_since = stamp
            if stamp - self.low_since < .16:
                return None
            self.adjusting_since = stamp
        if stamp - self.adjusting_since >= 2.5:
            raise GripContactLost('bounded take-up did not restore the measured pickup load')
        candidate = max(takeup_floor, width - FIRM_LEAD, self.hold - TAKEUP_SPEED * min(.04, elapsed))
        return candidate if candidate < self.hold else None
