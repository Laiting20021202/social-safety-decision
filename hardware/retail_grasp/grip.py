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
        return True

    def check(self, sample):
        stamp, width, torque = sample
        if stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        if self.closing_from is not None:
            retained = torque >= .28 and torque - self.baseline >= .35 and width - self.hold >= .002
        else:
            retained = True
        if (retained and abs(width - self.width) <= .003 and width - self.hold >= .0006
                and torque - self.baseline >= .055):
            self.lost = None
        elif self.lost is None:
            self.lost = stamp
        elif stamp - self.lost >= .22:
            raise GripContactLost('package contact lost during transport; holding the last short target')
