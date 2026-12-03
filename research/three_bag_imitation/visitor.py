"""Simulated intruder for the independent dual RGB-D guard challenge."""
from pathlib import Path

import numpy as np
from pxr import Gf

from libhand_scene import make_hand
from layout import HAND_ROT, HAND_SCALE


class Visitor:
    def __init__(self, stage, out, mode, hz):
        self.mode = mode
        self.hz = hz
        self.entry = None
        self.park = np.array([.235, .84, .265])
        # At y=.17 m the fingertips (extending 115 mm) enter the monitored
        # opening. The deeper challenge continues into the stocking space.
        self.reach = np.array([.235, .17 if mode=='entry_withdraw' else -.075, .265])
        self.translation = make_hand(stage, Path('/curl/assets/libhand'), out/'visitor-asset',
                                     HAND_SCALE, HAND_ROT, self.park)

    def update(self, tick, bag, phase):
        if self.entry is None and bag==0 and phase=='carry':
            self.entry = tick
        if self.entry is None:
            return
        elapsed = (tick-self.entry)/self.hz
        fraction = np.clip((elapsed-.25)/2.8, 0.,1.)
        if self.mode in ('withdraw','entry_withdraw') and elapsed>3.8:
            fraction = np.clip(1.-(elapsed-3.8)/2.8, 0.,1.)
        fraction = fraction*fraction*(3.-2.*fraction)
        self.translation.Set(Gf.Vec3d(*(self.park+(self.reach-self.park)*fraction)))
