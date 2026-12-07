import unittest

import numpy as np
from sim3d.dual_bridge import frames
from sim3d.model_inputs import panels


class InputPanelsTests(unittest.TestCase):
    def data(self):
        sample = {
            "rgb": np.full((360, 640, 3), 30, np.uint8),
            "wrist_rgb": np.full((360, 640, 3), 80, np.uint8),
            "tick": 200,
            "camera_stamps_ns": [100, 110],
        }
        for name in ("chest", "wrist"):
            sample[name + "_K"] = np.eye(3)
            sample[name + "_pose"] = np.eye(4)
        sources = [
            {k: v[k] for k in ("camera_id", "stamp_ns", "rgb_sha256")}
            for v in frames(sample)
        ]
        return sample, {
            "seq": 3,
            "tick": 200,
            "camera_sources": sources,
            "stereo_worker_sources": [dict(v) for v in sources],
        }

    def test_both_original_model_jpegs_are_displayed(self):
        sample, decision = self.data()
        a, b = panels(sample, decision)
        self.assertEqual(a.shape, (470, 640, 3))
        self.assertEqual(b.shape, a.shape)
        np.testing.assert_allclose(a[100, 100], 30)
        np.testing.assert_allclose(b[100, 100], 80)

    def test_changed_chest_or_wrist_cannot_be_shown_as_model_input(self):
        for name in ("rgb", "wrist_rgb"):
            sample, decision = self.data()
            sample[name].fill(130)
            with self.assertRaisesRegex(ValueError, "actual model input"):
                panels(sample, decision)

    def test_wrong_tick_or_worker_image_is_rejected(self):
        sample, decision = self.data()
        decision["tick"] += 1
        with self.assertRaises(ValueError):
            panels(sample, decision)
        sample, decision = self.data()
        decision["stereo_worker_sources"][1]["rgb_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "worker receipt"):
            panels(sample, decision)
