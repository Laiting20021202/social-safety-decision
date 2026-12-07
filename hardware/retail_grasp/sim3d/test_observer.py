"""A raised observer must clear the upcoming right-arm transit."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sim3d.bridge import observer_paths
from sim3d.stock_scene import transit_samples


class ObserverTests(unittest.TestCase):
    def sample(self, scan=False):
        q = np.zeros(16)
        q[:7] = [0.3, -0.7, 0.4, 1.5, 0.0, -0.5, -0.3]
        return {
            "q": q,
            "observer_nominal": q[:7],
            "path": np.zeros((20, 8)),
            "loaded": True,
            "seq": 4,
            "observer_scan": scan,
        }

    def test_clear_current_view_is_retained_without_a_left_move(self):
        sample = self.sample()
        calls = []

        def request(command):
            calls.append(command)
            self.assertEqual(command["op"], "validate")
            self.assertTrue(command["loaded"])
            np.testing.assert_allclose(
                np.asarray(command["points"])[:, :7], np.tile(sample["q"][:7], (20, 1))
            )
            return {"checked": 20}

        with tempfile.TemporaryDirectory() as path:
            observer_paths(Path(path), request, sample)
            result = json.loads((Path(path) / "left-views-004.json").read_text())
        self.assertTrue(result["keep_current"])
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(result["paths"][0], [sample["q"][:7]] * 2)

    def test_obstructed_view_is_rejected_and_replacement_is_connected(self):
        sample = self.sample(scan=True)

        def request(command):
            if command["op"] == "validate":
                if np.allclose(command["q"][:7], sample["q"][:7]):
                    raise ValueError("right/left collision")
                return {"checked": 20}
            self.assertEqual(command["op"], "connect")
            self.assertTrue(command["loaded"])
            return {"path": [sample["q"][:7].tolist(), command["goal"]]}

        with tempfile.TemporaryDirectory() as path:
            observer_paths(Path(path), request, sample)
            result = json.loads((Path(path) / "left-views-004.json").read_text())
        self.assertFalse(result["keep_current"])
        self.assertGreater(len(result["paths"]), 0)
        self.assertTrue(result["rejected"])
        for path in result["paths"]:
            self.assertFalse(np.allclose(path[-1], sample["q"][:7]))

    def test_dense_sampling_preserves_curve_grip_and_endpoints(self):
        curve = lambda u: np.full(7, 4 * np.sin(3 * u))
        sampled = transit_samples(curve, 0.022)
        self.assertGreater(len(sampled), 401)
        self.assertLessEqual(np.abs(np.diff(sampled[:, :7], axis=0)).max(), 0.010)
        np.testing.assert_allclose(sampled[:, 7], 0.022)
        np.testing.assert_allclose(sampled[0, :7], curve(0))
        np.testing.assert_allclose(sampled[-1, :7], curve(1))
        with self.assertRaises(ValueError):
            transit_samples(lambda u: np.full(7, np.nan), 0.02)


if __name__ == "__main__":
    unittest.main()
