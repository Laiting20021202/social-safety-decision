"""Pure checks for simulation fixture, RGB attachment and millimetre-step scope."""

import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from sim3d.plan_context import (
    FIXTURE_SIZES,
    STUDY_SHA,
    fixture_manifest,
    observation,
    repair_path,
)
from sim3d.test_known_objects import recorded_object


def manifest():
    centers = {
        "floor": [0, 0, -0.49],
        "support": [0, 0, -0.235],
        "feed_table": [0.04, -0.25, 0.026],
        "feed_edge": [0.064, -0.215, 0.059],
        "shelf": [0.265, -0.13, 0.107],
        "backboard": [0.376, -0.13, 0.257],
    }
    return {
        "scene_kind": "pinned_three_bag",
        "study_sha256": STUDY_SHA,
        "frame": "openarm_body_link0",
        "initial_registered_pouches": 0,
        "boxes": [
            {"id": name, "center": centers[name], "size": size}
            for name, size in FIXTURE_SIZES.items()
        ],
    }


def command(*, repair=False, objects=None):
    held = np.eye(4)
    held[:3, 3] = [0.01, 0.02, 0.03]
    source = {
        "source_tick": 9,
        "source_rgb_array_sha256": ["a" * 64, "b" * 64],
        "source_tool_pose": np.eye(4).tolist(),
        "source_rgb_pose": held.tolist(),
    }
    q = np.zeros(16)
    return {
        "op": "validate",
        "phase": "repair_backing" if repair else "raised_observer_transit",
        "q": q[:15].tolist(),
        "points": [q[:15].tolist(), q[:15].tolist()],
        "loaded": True,
        "raised": False,
        "sim_observation": {
            "tick": 10,
            "phase": "repair_backing" if repair else "carry",
            "source_q16": q.tolist(),
            "held_transform": held.tolist(),
            "attachment_source": "rgb_fit",
            "held_source": source,
            "world_objects": [] if objects is None else objects,
        },
    }


def linear_fk(q):
    pose = np.eye(4)
    pose[:3, 3] = q[:3]
    pose[:3, :3] = Rotation.from_rotvec([0, 0, q[3]]).as_matrix()
    return pose


class ContextTests(unittest.TestCase):
    def test_only_exact_pinned_scene_can_replace_fixtures(self):
        result = fixture_manifest(manifest())
        self.assertEqual({b["id"] for b in result["boxes"]}, set(FIXTURE_SIZES))
        for key, wrong in (
            ("scene_kind", "hardware"),
            ("study_sha256", "0" * 64),
            ("frame", "map"),
            ("initial_registered_pouches", 1),
        ):
            value = manifest()
            value[key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                fixture_manifest(value)
        for index, field, wrong in (
            (5, "size", [0.026, 0.66, 0.31]),
            (5, "id", "reference_pouch"),
            (0, "center", [0, 0, 0]),
            (3, "center", [0.064, 0, 0.059]),
        ):
            value = manifest()
            value["boxes"][index][field] = wrong
            with self.assertRaises(ValueError):
                fixture_manifest(value)

    def test_actual_held_has_q_tick_and_rgb_fk_binding(self):
        cmd = command()
        context = observation(cmd)
        np.testing.assert_allclose(
            context["held"], cmd["sim_observation"]["held_transform"]
        )
        self.assertFalse(context["repair"])
        for kind in (
            "q",
            "nan",
            "far",
            "nonrigid",
            "future",
            "sha",
            "source_pose",
            "missing_source",
        ):
            cmd = command()
            obs = cmd["sim_observation"]
            if kind == "q":
                cmd["q"][7] += 0.001
            if kind == "nan":
                obs["held_transform"][0][3] = float("nan")
            if kind == "far":
                obs["held_transform"][0][3] = 0.36
            if kind == "nonrigid":
                obs["held_transform"][0][0] = 2
            if kind == "future":
                obs["held_source"]["source_tick"] = 11
            if kind == "sha":
                obs["held_source"]["source_rgb_array_sha256"] = ["x", "y"]
            if kind == "source_pose":
                obs["held_source"]["source_tool_pose"][0][3] = 0.01
            if kind == "missing_source":
                obs.pop("held_source")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                observation(cmd)

    def test_explicit_assisted_pickup_remains_legacy_only_and_never_repair(self):
        cmd = command()
        obs = cmd["sim_observation"]
        obs.update(
            held_transform=[],
            held_source={},
            attachment_source="taught_assisted_pickup",
        )
        self.assertEqual(
            observation(cmd)["attachment_source"], "taught_assisted_pickup"
        )
        cmd["phase"] = obs["phase"] = "repair_backing"
        with self.assertRaisesRegex(ValueError, "requires RGB-held"):
            observation(cmd)
        self.assertIsNone(observation({"op": "validate"}))

    def test_left_candidate_is_explicit_and_fixed_and_right_q_stays_measured(self):
        cmd = command()
        cmd["q"][0] = 0.2
        for row in cmd["points"]:
            row[0] = 0.2
        with self.assertRaises(ValueError):
            observation(cmd)
        cmd["observer_candidate_left"] = True
        observation(cmd)
        for field, wrong in (("op", "connect"), ("phase", "repair_backing")):
            bad = copy.deepcopy(cmd)
            bad[field] = wrong
            with self.assertRaises(ValueError):
                observation(bad)
        bad = copy.deepcopy(cmd)
        bad["points"][1][0] += 0.01
        with self.assertRaises(ValueError):
            observation(bad)
        bad = copy.deepcopy(cmd)
        bad["q"][7] += 0.01
        with self.assertRaises(ValueError):
            observation(bad)

    def test_known_objects_bind_time_and_release_order(self):
        first, second = recorded_object(), recorded_object()
        second["id"] = "pouch_2"
        observation(command(objects=[first, second]))
        for objects in (
            [second],
            [second, first],
            [recorded_object(11)],
            [{**first, "source_kind": "simulator_gt"}],
        ):
            with self.assertRaises(ValueError):
                observation(command(objects=objects))

    def test_backing_allowance_selects_only_shelf_and_immediate_support(self):
        for count in (0, 1, 2):
            objects = [
                {**recorded_object(), "id": f"pouch_{i + 1}"} for i in range(count)
            ]
            cmd = command(repair=True, objects=objects)
            cmd["points"][-1][7] = 0.001
            result = repair_path(cmd, observation(cmd), linear_fk)
            self.assertEqual(
                result["allowed_pairs"],
                [
                    ("carried_pouch", "shelf"),
                    ("carried_pouch", f"pouch_{count}" if count else "backboard"),
                ],
            )
            self.assertEqual(len(result["points"]), 5)
            self.assertLessEqual(result["maximum_displacement_m"], 0.002)
            self.assertIn("not_force_or_deep_contact", result["contact_scope"])

    def test_backing_rejects_step_orientation_vertical_grip_left_and_midpath_excursions(
        self,
    ):
        for index, value in (
            (7, 0.00201),
            (9, 0.00031),
            (10, np.deg2rad(0.201)),
            (14, 0.001),
            (0, 0.001),
        ):
            cmd = command(repair=True)
            cmd["points"][-1][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                repair_path(cmd, observation(cmd), linear_fk)
        cmd = command(repair=True)
        cmd["points"].insert(1, list(cmd["points"][0]))
        cmd["points"][1][7] = 0.003
        with self.assertRaises(ValueError):
            repair_path(cmd, observation(cmd), linear_fk)
        # Even when endpoints agree, an intermediate FK branch cannot escape.
        cmd = command(repair=True)
        cmd["points"][-1][7] = 0.001

        def bowed(q):
            pose = linear_fk(q)
            pose[1, 3] = 0.01 * np.sin(np.pi * q[0] / 0.001)
            return pose

        with self.assertRaises(ValueError):
            repair_path(cmd, observation(cmd), bowed)

    def test_repair_accepts_measured_ik_residual_but_not_a_changed_scope(self):
        cmd = command(repair=True)
        cmd["points"][-1][7:11] = [0.000875, 0, 0.000180, np.deg2rad(0.1573)]
        result = repair_path(cmd, observation(cmd), linear_fk)
        self.assertLess(result["maximum_vertical_m"], 0.0003)
        for field, wrong in (
            ("loaded", False),
            ("raised", True),
            ("side", "left"),
            ("observer_candidate_left", True),
            ("op", "connect"),
        ):
            bad = copy.deepcopy(cmd)
            bad[field] = wrong
            with self.assertRaises(ValueError):
                observation(bad)


if __name__ == "__main__":
    unittest.main()
