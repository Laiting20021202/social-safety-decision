"""RGB support-plane geometry, including the observed pre-release regression."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from sim3d.placement_support import backing_report


def print_boundary(center, rotation):
    # The documented filled-pouch outline used by the pinned PouchPose model.
    y, z = np.meshgrid(np.linspace(-0.5, 0.5, 17), np.linspace(-0.5, 0.5, 23))
    rim = np.minimum((0.5 - abs(y)) * 0.118, (0.5 - abs(z)) * 0.168)
    half = 0.0003 + 0.0067 * np.clip(rim / 0.020, 0, 1)
    front = np.c_[-half.ravel(), y.ravel() * 0.118, z.ravel() * 0.168]
    return np.vstack([front, front * [-1, 1, 1]]) @ rotation.T + center


class PlacementSupportTests(unittest.TestCase):
    def test_rgb_failed_trial_gap_blocks_despite_deck_readiness(self):
        # Source: third run RGB PnP verify_bottom, not simulator object state.
        center = np.array([0.2761667321, -0.1282705651, 0.2178843062])
        rotation = np.array(
            [
                [0.6819990568, 0.6388436713, 0.3560281592],
                [-0.6619131705, 0.7462081968, -0.0710231071],
                [-0.3110437932, -0.1872220356, 0.9317723263],
            ]
        )
        normal = np.array([0.9062760270, -0.0081229005, -0.4226083072])
        report = backing_report(
            print_boundary(center, rotation), normal, 0.21077972793560218
        )
        self.assertFalse(report["backing_ready"])
        self.assertAlmostEqual(report["backing_gap_m"], 0.0126, delta=0.0001)
        self.assertAlmostEqual(report["closest_gap_m"], 0.0069, delta=0.0001)

    def test_plane_is_invariant_to_joint_frame_rotation_and_translation(self):
        outline = print_boundary(np.array([0.3, 0, 0.2]), np.eye(3))
        normal, offset = np.array([1, 0, 0]), 0.309
        first = backing_report(outline, normal, offset)
        rotation = Rotation.from_euler("xyz", [21, 47, -31], degrees=True).as_matrix()
        translation = np.array([-0.3, 1.1, 2.7])
        transformed_normal = rotation @ normal
        second = backing_report(
            outline @ rotation.T + translation,
            transformed_normal,
            offset + transformed_normal @ translation,
        )
        self.assertTrue(first["backing_ready"])
        self.assertAlmostEqual(first["backing_gap_m"], second["backing_gap_m"])

    def test_one_corner_near_backing_is_not_the_support_statistic(self):
        outline = np.zeros((100, 3))
        outline[:, 0] = 0.48
        outline[-1, 0] = 0.5
        report = backing_report(outline, [1, 0, 0], 0.5)
        self.assertEqual(report["closest_gap_m"], 0.0)
        self.assertFalse(report["backing_ready"])

    def test_missing_or_nonmetric_plane_is_rejected(self):
        outline = print_boundary(np.zeros(3), np.eye(3))
        for points, normal, offset in [
            (outline[:2], [1, 0, 0], 0.5),
            (outline, [2, 0, 0], 0.5),
            (outline * np.nan, [1, 0, 0], 0.5),
            (outline, [1, 0, 0], np.nan),
        ]:
            with (
                self.subTest(normal=normal, offset=offset),
                self.assertRaisesRegex(ValueError, "metric RGB"),
            ):
                backing_report(points, normal, offset)


if __name__ == "__main__":
    unittest.main()
