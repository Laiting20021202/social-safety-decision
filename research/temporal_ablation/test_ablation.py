import unittest

import numpy as np
import pandas as pd

from diagnostics import coverage_at_count
from duration import measured_seconds
from score import bounds_iou, obstruction
from summarize import MODES, SEED, paired


class ReplayTest(unittest.TestCase):
    def test_seconds_respect_unknown_and_large_gaps(self):
        times = [0, 400, 900, 1300, 1700, 3500, 4100]
        df = pd.DataFrame(
            [
                dict(
                    mode=m,
                    time_ns=t * 10**6,
                    block="unmatched" if t == 900 else "strong",
                    front_recall=float(t != 400 or m == "on"),
                )
                for m in MODES
                for t in times
            ]
        )
        r = measured_seconds(df)
        self.assertEqual(r["n_intervals"], 3)
        self.assertAlmostEqual(r["off"], 1.0)
        self.assertAlmostEqual(r["on"], 1.4)
        self.assertIsNone(measured_seconds(df, 0.2))

    def test_equal_count(self):
        # Two draws from four cells. Two hits in the population miss only one pair in six.
        self.assertAlmostEqual(coverage_at_count(4, 2, np.array([2])), 5 / 6)
        self.assertEqual(coverage_at_count(0, 0, np.array([0])), 0)
        self.assertEqual(coverage_at_count(3, 3, np.array([1, 0])), 0.5)

    def test_projection_rejects_objects_behind_target(self):
        K = np.array([[100, 0, 320], [0, 100, 180], [0, 0, 1]])
        face = np.array([[0, 0, 2], [1, 1, 2]])
        nearer = np.array([[-0.1, -0.1, 1], [0.1, -0.1, 1], [0.1, 0.1, 1], [-0.1, 0.1, 1]])
        self.assertEqual(obstruction(face, nearer, np.eye(4), K), 0.5)
        self.assertEqual(obstruction(face, nearer * 3, np.eye(4), K), 0)

    def test_bounds_and_touch(self):
        lo, hi = np.zeros(3), np.ones(3)
        self.assertEqual(bounds_iou([lo, hi], lo, hi), 1)
        self.assertEqual(bounds_iou([lo + 1, hi + 1], lo, hi), 0)

    def test_paired_bootstrap(self):
        df = pd.DataFrame(
            [[0.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 0.0, np.nan]], columns=MODES
        )
        result = paired(df, np.random.default_rng(SEED))
        self.assertEqual((result["n_trials"], result["higher"], result["equal"]), (2, 1, 1))
        self.assertEqual((result["delta"], result["ci_low"], result["ci_high"]), (0.5, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
