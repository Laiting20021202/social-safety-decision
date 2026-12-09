"""Predict elastic jaw relaxation from recent encoder samples before raising preload."""
from collections import deque
import json
import math
from pathlib import Path


class GripResponse:
    def __init__(self):
        model = json.loads(Path(__file__).with_name('grip-response.json').read_text())
        self.stiffness = float(model['shaft_nm_per_m'])
        if model['version'] != 1 or not 50. <= self.stiffness <= 250.:
            raise ValueError('Invalid loaded-finger calibration')
        self.history = deque()

    def anticipates_loss(self, stamp, deflection, load_deficit_m, band_m):
        """Require measured loss plus falling elastic deflection; all distances are per finger."""
        history = self.history
        if not all(map(math.isfinite, (stamp, deflection, load_deficit_m, band_m))) or band_m <= 0.:
            history.clear()
            return False
        if history and (stamp <= history[-1][0] or stamp - history[-1][0] > .25):
            history.clear()
        while history and stamp - history[0][0] > .45:
            history.popleft()
        history.append((stamp, deflection))
        span = stamp - history[0][0]
        if span < .25 or load_deficit_m < .55 * band_m:
            return False
        fall = history[0][1] - deflection
        if fall < .00010:
            return False
        forecast = min(.45 * band_m, .30 * fall / span)
        return load_deficit_m + forecast >= band_m
