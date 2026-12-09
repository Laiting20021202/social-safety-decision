"""Per-pouch contact supervision for the simulated V10 finger drives."""
from collections import deque
from statistics import median

import numpy as np

from grip import LOAD_BAND, TAKEUP_BUDGET, TAKEUP_SPEED
from grip_response import GripResponse


class TransportFeedback:
    def __init__(self):
        self.response = GripResponse()
        self.load_n = self.initial_load_n = None
        self.lift_loads = deque(maxlen=30)
        self.extra_close = 0.
        self.low_since = self.lost_since = None
        self.peak_lag = 0.
        self.catchups = 0

    def observe(self, time_s, measured_width_m, requested_m, normal_force_n, two_contacts, dt):
        # Both forces are measured by PhysX contact reporting. No disturbance
        # setting is an input to the controller. The measured compression scale
        # transfers through the simulated prismatic stiffness, not a torque ratio.
        gap = measured_width_m - requested_m
        if not two_contacts:
            if self.lost_since is None:
                self.lost_since = time_s
            self.low_since = None
            return time_s - self.lost_since >= .22
        self.lost_since = None
        if self.load_n is None:
            self.load_n = normal_force_n
            self.initial_load_n = median(self.lift_loads) if self.lift_loads else normal_force_n
        self.load_n += min(1., dt/.12) * (normal_force_n - self.load_n)
        deficit = (self.initial_load_n - self.load_n) / 4000.
        band = LOAD_BAND / self.response.stiffness
        early = self.response.anticipates_loss(time_s, gap, deficit, band)
        if deficit < band and not early:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = time_s
        elif time_s - self.low_since >= .16:
            self.extra_close = min(TAKEUP_BUDGET, .0025 - .0002, self.extra_close + min(TAKEUP_SPEED * dt, max(0., deficit)))
        return False


def drive_targets(requested, right, fingers, condition, phase, elapsed, first, paused, extra_close):
    """Faults act on the drives. Only the simulator sees the injected bias."""
    output = requested.copy()
    if phase in ('carry', 'align', 'seat', 'press'):
        output[fingers] = np.maximum(.0002, output[fingers] - extra_close)
    if not first:
        return output
    moving_bag = phase in ('carry', 'align', 'seat', 'press')
    if condition in ('compliance', 'combined') and moving_bag:
        # Gradual loss of effective pad preload, in the range of measured jaw travel.
        relief = min(.00285, .0008 * max(0., elapsed - .6)) if phase == 'carry' else .00285
        output[fingers] += relief
    if condition in ('lag', 'combined') and phase == 'carry' and paused is not None:
        output[right] = paused
    if condition == 'drop' and phase == 'carry' and elapsed >= 1.2:
        output[fingers] = .040
    if condition == 'miss' and phase in ('close', 'lift'):
        output[fingers] = .040
    return output
