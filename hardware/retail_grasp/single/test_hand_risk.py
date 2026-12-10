"""No cameras or actuation. Verify disagreement, missing pose and no-hand handling."""

import unittest
from unittest.mock import Mock

import numpy as np

from hand_risk import compare, corrected_band, variants


class HandRiskTests(unittest.TestCase):
    def setUp(self):
        self.sweep = Mock()
        self.sweep.hand_intersection.return_value = None
        self.fitted = (np.eye(4), np.eye(4))
        self.box = [[132, 52, 20, 20]]

    def result(self, boxes, pose=None):
        return compare(self.sweep, [0.] * 15, self.fitted, [np.eye(3)] * 2, pose, boxes)

    def test_no_hand_is_not_clearance(self):
        self.assertEqual(self.result([[], []]), ("NO_HAND", {}))
        self.sweep.hand_intersection.assert_not_called()

    def test_missing_wrist_cannot_vote_outside(self):
        self.assertEqual(self.result([[], self.box])[0], "UNRESOLVED_WRIST")
        self.sweep.hand_intersection.assert_not_called()
        self.assertEqual(self.result([[], self.box], np.eye(4))[0], "OUTSIDE")

    def test_mount_sensitive_projection(self):
        self.sweep.hand_intersection.side_effect = [None, None, ("planned",), None]
        label, votes = self.result([self.box, []])
        self.assertEqual(label, "SENSITIVE")
        self.assertEqual(votes["chest_z_-22mm"], ["overlap", "absent"])

    def test_raw_seed_does_not_mask_corrected_agreement(self):
        self.sweep.hand_intersection.side_effect = [("planned",), None, None, None]
        label, votes = self.result([self.box, []])
        self.assertEqual(label, "SENSITIVE")
        self.assertEqual(corrected_band(votes), "OUTSIDE")
        self.assertEqual(corrected_band(self.result([[], self.box])[1]), "UNRESOLVED_WRIST")

    def test_sweep_cannot_mutate_mount(self):
        cases = dict(variants(self.fitted))
        self.assertEqual(cases["chest_z_+22mm"][0][2, 3], .022)
        self.assertEqual(cases["chest_z_-22mm"][0][2, 3], -.022)
        np.testing.assert_array_equal(self.fitted[0], np.eye(4))
        self.sweep.hand_intersection.return_value = ("planned",)
        self.assertEqual(self.result([self.box, []])[0], "OVERLAP")
