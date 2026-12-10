import unittest
from types import SimpleNamespace

import numpy as np
from active.metric import BASE, SelfFilter
from route import SHELF
from sim3d import known_objects, test_dual_world


def recorded_object(tick=10):
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0, 0.25]
    return {
        "id": "pouch_1",
        "pose": pose.tolist(),
        "half": [0.020, 0.075, 0.100],
        "source_kind": "dual_rgb_print",
        "source_tick": tick,
        "source_rgb_array_sha256": ["a" * 64, "b" * 64],
    }


class KnownObjectsTests(unittest.TestCase):
    def test_detach_prior_has_traceable_rgb_and_fk_without_claiming_new_rgb(self):
        obj = recorded_object()
        obj.update(
            source_kind="released_fk_prior",
            pose_tick=12,
            source_rgb_pose=obj["pose"],
            source_tool_pose=np.eye(4).tolist(),
            release_tool_pose=np.eye(4).tolist(),
        )
        self.assertEqual(known_objects.validate([obj], 12)[0]["source_tick"], 10)
        for changed in (
            {**obj, "pose_tick": 13},
            {**obj, "pose_tick": 9},
            {**obj, "pose": np.eye(4).tolist()},
        ):
            with self.assertRaises(ValueError):
                known_objects.validate([changed], 12)

    def test_known_pouch_stays_in_collision_world_without_becoming_intrusion(self):
        fixture = test_dual_world.DualTests()
        fixture.setup_world()
        fixture.points = np.tile([0.3, 0, 0.25], (50, 1))
        fixture.world.set_objects([recorded_object()], 10)
        scene = fixture.update()
        self.assertEqual(scene["known_object_points"], 50)
        self.assertEqual(scene["foreground"], 0)
        self.assertEqual(scene["known_object_count"], 1)
        self.assertTrue(scene["boxes_mm"])
        self.assertTrue(scene["unknown_between_rays"])
        self.assertEqual(
            fixture.world.unavailable(1_100_000_000, "failure")["known_object_count"], 1
        )

    def test_hand_touching_known_pouch_remains_foreign(self):
        fixture = test_dual_world.DualTests()
        fixture.setup_world()
        fixture.points = np.tile([0.3, 0, 0.25], (50, 1))
        fixture.world.set_objects([recorded_object()], 10)
        scene = fixture.update(hand=True)
        self.assertEqual(scene["known_object_points"], 0)
        self.assertEqual(scene["human_points"], 50)
        self.assertEqual(scene["foreground"], 50)

    def test_unknown_source_future_pose_and_duplicate_id_are_rejected(self):
        obj = recorded_object()
        for objects in (
            [recorded_object(11)],
            [obj, obj],
            [{**obj, "source_kind": "simulator_gt"}],
            [{**obj, "source_rgb_array_sha256": []}],
        ):
            with self.assertRaises(ValueError):
                known_objects.validate(objects, 10)

    def test_held_filter_margin_is_bounded_and_legacy_default_is_unchanged(self):
        model = SimpleNamespace(
            frames=lambda _: {BASE: np.eye(4), SHELF["tip_link"]: np.eye(4)}
        )
        robot = SelfFilter(model, [])
        pts = np.array([[0.02224, 0, 0]])
        args = (pts, np.zeros(16), np.array([-0.3, 0, 0]), np.eye(4))
        self.assertFalse(robot.ownership(*args)[1][0])
        self.assertTrue(robot.ownership(*args, payload_padding=0.006)[1][0])
        for bad in (-0.01, 0.013, np.nan):
            with self.assertRaises(ValueError):
                robot.ownership(*args, payload_padding=bad)
