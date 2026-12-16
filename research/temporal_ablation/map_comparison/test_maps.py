"""Reference checks for fixed-grid fusion, scoring and chronology."""

import os
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve
from scipy.spatial import cKDTree
from volume import GRID, VOXEL

from evaluate import metrics
from motion import neighbours, outside, supported
from predict import SHAPE, START, fuse, protected


class MapTest(unittest.TestCase):
    def test_simultaneous_requires_same_time_and_two_targets(self):
        import pandas as pd

        from joint_support import match
        from predict import PRIMARY

        samples = [(1, t, k) for t in (12, 14, 18) for k in PRIMARY]
        fixed = pd.DataFrame(samples, columns=["attempt", "time_ns", "method"])
        moving = fixed.copy()
        fixed["coverage"] = np.repeat([0.6, 0.4, 0.5], 4)
        fixed["block"] = "strong"
        moving["new_support"] = np.repeat([0.4, 0.6, 0.5], 4)
        moving["threshold_mm"] = 75
        result = match(fixed, moving.iloc[::-1]).sort_values("time_ns")
        self.assertEqual(result.both50.tolist(), [0] * 8 + [1] * 4)
        self.assertEqual(result.both25.sum(), 12)
        self.assertEqual(result.both75.sum(), 0)
        with self.assertRaises(AssertionError):
            match(fixed.iloc[1:], moving)
        with self.assertRaises(pd.errors.MergeError):
            match(pd.concat([fixed, fixed.iloc[:1]]), moving)

    def maps(self, s, f, m):
        return dict(fuse(Path(os.environ["MAP_LIB"]), s, f, m))

    def test_history_free_and_no_wrap(self):
        s = np.zeros((5, *SHAPE), "u1")
        f, m = np.zeros_like(s), np.zeros_like(s)
        s[0, 0, 0, 0] = 255
        f[2:, 0, 0, 0] = 255
        result = self.maps(s, f, m)
        self.assertEqual(result["octomap"][:, 0, 0, 0].tolist(), [1, 1, 1, 1, 0])
        self.assertEqual(result["temporal_bytes"][:, 0, 0, 0].tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(result["bgk"][:, 0, 0, 0].tolist(), [1, 1, 0, 0, 0])
        self.assertFalse(any(a[:, -1].any() for a in result.values()))
        self.assertFalse(any(a[:, :, :, -1].any() for a in result.values()))
        self.assertTrue(result["bgk"][0, 1, 0, 0])
        self.assertFalse(result["bgk"][0, 2, 0, 0])

    def test_protection_is_after_readout(self):
        cells = [START.tolist(), [0, 0, 0], (START + SHAPE).tolist()]
        m = protected([{"on": {"cells": cells, "count": 3}}, {"on": {"cells": [], "count": 0}}])
        self.assertEqual(m.sum(), 1)
        s = np.zeros_like(m)
        s[0, 0, 0, 0] = 255
        for result in self.maps(s, np.zeros_like(m), m).values():
            self.assertEqual(result[:, 0, 0, 0].tolist(), [1, 0])

    def test_independent_updates(self):
        rng = np.random.default_rng(562)
        s = rng.integers(0, 105, size=(4, *SHAPE), dtype="u1")
        f = rng.integers(0, 2, size=s.shape, dtype="u1") * 255
        mask = (rng.random(s.shape) < 0.13).astype("u1")
        pred = self.maps(s, f, mask)
        axes = np.indices((3, 3, 3)) - 1
        u = np.linalg.norm(axes, axis=0) / 2
        w = 10 * ((2 + np.cos(2 * np.pi * u)) * (1 - u) / 3 + np.sin(2 * np.pi * u) / (2 * np.pi))
        a = b = np.full(SHAPE, 0.001)
        odds = np.zeros(SHAPE)
        for j in range(len(s)):
            hit = (s[j] > 76).astype(float)
            miss = ((f[j] > 0) & (s[j] < 31)).astype(float)
            ax = a + convolve(hit, w, mode="constant")
            bx = b + convolve(miss, w, mode="constant")
            mean = ax / (ax + bx)
            target = (mean > 0.5) & (mean * (1 - mean) / (ax + bx + 1) < 0.05)
            # Exact ties between differently ordered floating sums can round either way.
            resolved = abs(mean - 0.5) > 1e-12
            np.testing.assert_array_equal(pred["bgk"][j][resolved], target[resolved])
            a, b = np.where(mask[j], a, ax), np.where(mask[j], b, bx)
            next_odds = np.clip(
                odds + hit * np.log(0.7 / 0.3) + miss * np.log(0.4 / 0.6), -2.0, 3.5
            )
            np.testing.assert_array_equal(pred["octomap"][j], next_odds > 0)
            odds = np.where(mask[j], odds, next_odds)

    def test_support_and_zero_budget(self):
        from scipy.sparse import csr_matrix

        link = csr_matrix(np.eye(2, dtype=int))
        scores = metrics(
            np.array([[0, 0], [1, 1]], dtype="u1"),
            np.array([1, 0], bool),
            link,
            link,
            link,
            np.array([0, 1]),
        )
        np.testing.assert_allclose(scores["matched"], [0, 0.5])
        np.testing.assert_allclose(scores["stock_f1"], [0, 2 / 3])
        self.assertTrue(np.isnan(scores["near_share"][0]))

    def test_motion_lookup_matches_brute_force(self):
        rng = np.random.default_rng(521)
        pts = rng.uniform(GRID.min(axis=0), GRID.max(axis=0), size=(650, 3))
        grid = rng.random(len(GRID)) < 0.07
        expected = cKDTree(GRID[grid]).query(pts)[0] <= VOXEL
        np.testing.assert_array_equal(supported(grid, neighbours(pts)), expected)
        self.assertEqual(
            outside(np.array([[0.01, 0, 0], [0.026, 0, 0]]), [-1] * 3, [0] * 3).tolist(),
            [False, True],
        )


if __name__ == "__main__":
    unittest.main()
