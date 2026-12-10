import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from sim3d.dual_depth import conservative_depth, similarity
from sim3d.stereo import validate_pair
from sim3d.test_dense import arrays, packets


class RegistrationTests(unittest.TestCase):
    def test_recovers_scale_rotation_and_translation_without_depth(self):
        rng = np.random.default_rng(43)
        x = rng.normal(0, 0.08, (80, 3))
        R = Rotation.from_rotvec([0.2, -0.1, 0.4]).as_matrix()
        y = 0.44 * x @ R + [0.2, -0.1, 0.3]
        s, rotation, t = similarity(x, y)
        np.testing.assert_allclose(s * x @ rotation + t, y, atol=1e-12)
        self.assertAlmostEqual(s, 0.44)

    def test_line_and_small_or_nonfinite_input_cannot_register(self):
        line = np.tile(np.linspace(0, 1, 50)[:, None], (1, 3))
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            similarity(line, line)
        with self.assertRaisesRegex(ValueError, "30"):
            similarity(line[:10], line[:10])
        line[4, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            similarity(line, line)


class LowerDepthTests(unittest.TestCase):
    def evidence(self):
        frames = validate_pair(packets())
        xyz = np.c_[np.linspace(-0.05, 0.25, 60), np.full(60, 0.1), np.full(60, 1.2)]
        uv = []
        for view in frames:
            p = (xyz - view["base_from_optical"][:3, 3]) @ view["base_from_optical"][
                :3, :3
            ]
            xy = p @ view["K"].T
            uv.append(xy[:, :2] / xy[:, 2:])
        match = {
            "processed": True,
            "views": frames,
            "xyz_base": xyz,
            "pixel_uv": np.array(uv),
        }
        dense = dict(processed=True, views=[dict(v) for v in frames], **arrays(frames))
        return match, dense, frames

    def test_known_metric_scale_and_subtraction_do_not_claim_clearance(self):
        match, dense, frames = self.evidence()
        r = conservative_depth(match, dense, frames)
        np.testing.assert_allclose(r["depth_m"], 1.0)
        np.testing.assert_allclose(r["lower_m"][r["valid"]], 0.95)
        self.assertFalse(r["clearance_claim"])

    def test_invalid_neighbour_is_not_filled_as_free(self):
        for value in (np.nan, -1, 0, np.inf):
            match, dense, frames = self.evidence()
            dense["depth"][1, 60, 60] = value
            r = conservative_depth(match, dense, frames)
            self.assertFalse(r["valid"][1, 58:63, 58:63].any())
            self.assertTrue(np.isnan(r["lower_m"][1, 58:63, 58:63]).all())

    def test_different_camera_calibration_or_image_is_rejected(self):
        for key in ("calibration_sha256", "rgb_sha256", "stamp_ns"):
            match, dense, frames = self.evidence()
            dense["views"][1][key] = "different"
            with self.assertRaisesRegex(ValueError, "Unrelated"):
                conservative_depth(match, dense, frames)

    def test_one_camera_without_metric_support_is_unknown(self):
        match, dense, frames = self.evidence()
        dense["depth"][1] = np.nan
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            conservative_depth(match, dense, frames)

    def test_processed_pair_with_no_overlap_stays_unknown(self):
        match, dense, frames = self.evidence()
        match.update(xyz_base=np.empty((0, 3)), pixel_uv=np.empty((2, 0, 2)))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            conservative_depth(match, dense, frames)


if __name__ == "__main__":
    unittest.main()
