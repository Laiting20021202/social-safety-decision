"""Regress directionality and the hand-only resume latch."""

import unittest

import numpy as np
from sim3d.hand_motion import HandPolicy, forecast, track
from sim3d.shared_semantics import pose_update


def box(center, radius):
    center = np.asarray(center)
    return np.array([center - radius, center + radius])


class HandMotionTests(unittest.TestCase):
    def test_same_hand_position_approach_and_retreat_differ(self):
        stamp = np.linspace(0, 0.45, 10)
        route = np.repeat(box([0.35, 0, 0.3], 0.03)[None, None], len(stamp), axis=0)
        hand = {"box": box([0.35, 0.29, 0.3], 0.026)}
        arriving = forecast(
            route, stamp, [{**hand, "velocity": np.array([0, -0.8, 0])}]
        )
        departing = forecast(
            route, stamp, [{**hand, "velocity": np.array([0, 0.8, 0])}]
        )
        self.assertIsNotNone(arriving)
        self.assertGreater(arriving, 0)
        self.assertIsNone(departing)

    def test_second_hand_and_unobserved_identity(self):
        a = {"box": box([0.3, 0.15, 0.3], 0.025)}
        b = {"box": box([0.4, -0.15, 0.3], 0.025)}
        now = [{"box": a["box"] + [0, -0.02, 0]}, {"box": b["box"] + [0, 0.025, 0]}]
        hand = track([a, b], now, 0.1)
        np.testing.assert_allclose(hand[0]["velocity"], [0, -0.2, 0])
        np.testing.assert_allclose(hand[1]["velocity"], [0, 0.25, 0])
        self.assertTrue(all(h["velocity"] is None for h in track([a, b], now, 1.0)))

    def test_resume_requires_three_independent_clear_steps(self):
        witness = HandPolicy()
        witness.update_hold(True)
        for _ in range(2):
            self.assertFalse(witness.update_hold(False))
            self.assertTrue(witness.held)
        self.assertTrue(witness.update_hold(False))
        self.assertFalse(witness.held)

    def test_small_seating_pose_shift_is_used_but_large_shift_is_rejected(self):
        np.testing.assert_allclose(
            pose_update([0.312, 0, 0], [0.3, 0, 0]), [0.012, 0, 0]
        )
        np.testing.assert_allclose(pose_update([0.302, 0, 0], [0.3, 0, 0]), 0)
        with self.assertRaises(ValueError):
            pose_update([0.33, 0, 0], [0.3, 0, 0])
