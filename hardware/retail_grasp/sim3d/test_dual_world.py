"""Evidence/ownership regressions, including sparse-empty != free space."""

import unittest

import numpy as np
from active.temporal_control import scene_command
from sim3d.dual_world import DualWorld, hand_route_overlap


class Robot:
    def __init__(self, own=False, payload=False, shadow=False):
        self.own, self.payload = own, payload
        self.shadow = shadow

    def mask(self, p, q):
        return np.zeros(len(p), bool)

    def ownership(self, p, *args, **kwargs):
        return (
            np.full(len(p), self.own),
            np.full(len(p), self.payload),
            np.zeros(len(p), bool),
            np.full(len(p), self.shadow),
        )


class DualTests(unittest.TestCase):
    def setup_world(self, robot=None):
        self.K = np.array([[100.0, 0, 32], [0, 100, 32], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, 3] = [0.3, 0, -0.4]
        self.world = DualWorld(
            {
                "depth": np.full((64, 64), 0.7),
                "K": self.K,
                "pose": pose,
                "q": np.zeros(16),
            },
            robot or Robot(),
        )
        self.views = [
            {
                "camera_id": name,
                "stamp_ns": 1_000_000_000,
                "rgb_sha256": "a" * 64,
                "K": self.K,
                "base_from_optical": pose.copy(),
            }
            for name in ["chest", "wrist"]
        ]
        self.views[1]["base_from_optical"][0, 3] += 0.1
        self.points = self.world.anchor[2000:2050]

    def update(self, hand=False):
        semantic = {
            "views": [
                dict(v, processed=True, human_mask=np.full((64, 64), hand, bool))
                for v in self.views
            ]
        }
        return self.world.update(
            {"views": self.views, "xyz_base": self.points},
            semantic,
            self.views,
            np.zeros(16),
        )[0]

    def test_static_matches_do_not_authorize_unobserved_route(self):
        self.setup_world()
        for i in range(3):
            for view in self.views:
                view["stamp_ns"] += 100_000_000
            scene = self.update()
        self.assertEqual(scene["clear_count"], 3)
        scene["capture_sha256"] = "capture"
        with self.assertRaisesRegex(ValueError, "Sparse"):
            scene_command(scene, "capture", scene["stamp_ns"])
        scene["boxes_mm"] = [[100, 0, 100, 110, 10, 110]]
        with self.assertRaisesRegex(ValueError, "Sparse"):
            scene_command(scene, "capture", scene["stamp_ns"])

    def test_contact_hand_survives_robot_payload_and_static_labels(self):
        for kind in (Robot(own=True), Robot(payload=True), Robot(shadow=True)):
            self.setup_world(kind)
            result = self.update(hand=True)
            self.assertEqual(result["human_points"], 50)
            self.assertEqual(result["self_points"], 0)
            self.assertEqual(result["payload_points"], 0)
            self.assertGreater(result["foreground"], 0)
            self.assertTrue(result["boxes_mm"])

    def test_hidden_stereo_ghost_is_unknown_not_obstacle_or_clear(self):
        self.setup_world(Robot(shadow=True))
        self.points = self.points + [0, 0, -0.08]
        result = self.update()
        self.assertEqual(result["occluded_points"], 50)
        self.assertEqual(result["foreground"], 0)
        self.assertTrue((self.world.point_labels == 5).all())
        self.assertTrue(result["unknown_between_rays"])

    def test_one_camera_repeating_exposure_is_rejected(self):
        self.setup_world()
        self.views[1]["stamp_ns"] += 20_000_000
        self.update()
        self.views[0]["stamp_ns"] += 10_000_000
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.update()

    def test_failed_frame_preserves_occupancy_and_resets_clear_sequence(self):
        self.setup_world()
        first = self.update(hand=True)
        self.assertTrue(first["boxes_mm"])
        for value in self.world.occupied.values():
            value[1] = 2
        scene = self.world.unavailable(1_100_000_000, "no stereo overlap")
        self.assertTrue(scene["covered"])
        self.assertTrue(scene["boxes_mm"])
        self.assertTrue(all(value[1] == 0 for value in self.world.occupied.values()))
        for view in self.views:
            view["stamp_ns"] = 1_200_000_000
        self.update()

    def test_foreign_identity_and_missing_view_are_rejected(self):
        self.setup_world()
        semantic = {
            "views": [
                dict(v, processed=True, human_mask=np.zeros((64, 64), bool))
                for v in self.views
            ]
        }
        semantic["views"][1]["rgb_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "another exposure"):
            self.world.update(
                {"views": self.views, "xyz_base": self.points},
                semantic,
                self.views,
                np.zeros(16),
            )
        self.views.pop()
        with self.assertRaisesRegex(ValueError, "Both"):
            self.update()

    def test_legacy_hand_only_output_is_not_complete_human_evidence(self):
        self.setup_world(Robot(own=True))
        semantic = {
            "views": [
                dict(v, processed=True, hand_mask=np.zeros((64, 64), bool))
                for v in self.views
            ]
        }
        with self.assertRaisesRegex(ValueError, "Complete human"):
            self.world.update(
                {"views": self.views, "xyz_base": self.points},
                semantic,
                self.views,
                np.zeros(16),
            )

    def test_forearm_only_in_wrist_overrides_own_and_payload(self):
        self.setup_world(Robot(own=True, payload=True))
        semantic = {
            "views": [
                dict(
                    v,
                    processed=True,
                    hand_mask=np.zeros((64, 64), bool),
                    human_mask=np.full((64, 64), i == 1, bool),
                )
                for i, v in enumerate(self.views)
            ]
        }
        result, _, _ = self.world.update(
            {"views": self.views, "xyz_base": self.points},
            semantic,
            self.views,
            np.zeros(16),
        )
        self.assertGreater(result["human_points"], 0)
        self.assertTrue(result["boxes_mm"])
        self.assertGreater(int((self.world.point_labels == 3).sum()), 0)

    def test_side_only_hand_can_intersect_route_with_no_stereo_hand_point(self):
        self.setup_world()
        semantic = {
            "views": [
                dict(v, processed=True, human_mask=np.full((64, 64), i == 1, bool))
                for i, v in enumerate(self.views)
            ]
        }
        hits = hand_route_overlap([[0.3, 0, 0.2]], self.views, semantic)
        self.assertEqual(hits[0]["swept_hits"], 0)
        self.assertEqual(hits[1]["swept_hits"], 1)


if __name__ == "__main__":
    unittest.main()
