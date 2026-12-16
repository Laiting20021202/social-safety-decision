import unittest

import numpy as np
from isaac_hand_evidence import stopped_at

from evaluate import assign
from visibility import classify, optical_rays


class OcclusionTest(unittest.TestCase):
    def test_slab_needs_rendered_depth(self):
        v = np.tile([0.0, 0.0, 2.0], (10, 1))
        k = np.diag([200.0, 200.0, 1.0])
        panel = [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.01]]

        def view(depth, card=panel, vertex=v):
            return optical_rays(vertex, np.eye(4), k, card, np.full(len(v), depth))

        hidden = view(1000)
        self.assertEqual(classify([hidden, hidden]), "both_blocked")
        self.assertEqual(view(1007)["blocked"], 0)
        self.assertEqual(view(0)["blocked"], 0)
        self.assertEqual(view(2000)["visible"], 1)
        self.assertEqual(view(2500, [[-1, -1, 2.5], [1, 1, 2.6]])["blocked"], 0)
        self.assertEqual(view(1000, vertex=v + [8.0, 0.0, 0.0])["projected"], 0)
        self.assertEqual(view(1000, vertex=-v)["projected"], 0)
        self.assertEqual(classify([hidden, view(0)]), "masked_uncertain")
        self.assertEqual(
            classify([hidden, dict(view(2000), visible=3)]), "one_blocked_other_visible"
        )
        self.assertEqual(classify([dict(hidden, projected=9, blocked=9)] * 2), "unobserved")

    def test_no_double_credit(self):
        hand = dict(lo=np.zeros(3), hi=np.ones(3))
        self.assertEqual(len(assign([hand, hand], [[hand["lo"], hand["hi"]]])), 1)
        self.assertFalse(assign([hand], [[np.ones(3), np.ones(3) * 2]]))
        self.assertFalse(assign([hand], []))

    def test_velocity_gaps(self):
        self.assertIsNone(stopped_at([(0, 0), (120_000_000, 0)], 0, 130_000_000))
        self.assertEqual(stopped_at([(t * 20_000_000, 0) for t in range(6)], 0, 110_000_000), 0)
