"""Regression tests require neither hardware, SSH, ROS nor Docker."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import station
from capture import CAMERAS
from geometry import at_exposure, decode, mount_from_views, project, registration, rigid
from planner import dense, pose, timing, sequence, ARM, FINGER
from preview import main, lift_check, survey_start
from scene import check_reference, components, printed_face, rgb_guard, slots, support
from wire import BUS


def transform(rng):
    return pose(Rotation.from_rotvec(rng.normal(size=3) * 0.45).as_matrix(), rng.normal(size=3) * 0.25)


def encoded(image):
    return cv2.imencode(".jpg", image)[1]


class Geometry(unittest.TestCase):
    def test_registration_handles_outliers(self):
        rng = np.random.default_rng(222)
        a = rng.uniform(-0.25, 0.25, (220, 3))
        t = transform(rng)
        b = project(t, a)
        b[:10] += 0.13
        recovered, stats = registration(a, b)
        self.assertGreater(stats["holdout"], 10)
        np.testing.assert_allclose(t, recovered, atol=1e-9)
        with self.assertRaises(ValueError):
            registration(a[:12], b[:12])
        with self.assertRaises(ValueError):
            registration(a, b[::-1])

    def test_mount_uses_unseen_poses(self):
        rng = np.random.default_rng(43)
        bc, hw = transform(rng), transform(rng)
        rows = []
        for _ in range(8):
            bh = transform(rng)
            rows.append((bh, np.linalg.solve(bc, bh @ hw)))
        solution = mount_from_views(rows)
        self.assertFalse(solution["independent_metrology"])
        np.testing.assert_allclose(hw, solution["hand_from_wrist"], atol=1e-6)
        np.testing.assert_allclose(bc, solution["base_from_chest"], atol=1e-6)
        with self.assertRaises(ValueError):
            mount_from_views(rows[:5])
        with self.assertRaises(ValueError):
            mount_from_views(rows[:1] * 6)
        rows[-1][1][0, 3] += 0.05
        with self.assertRaises(ValueError):
            mount_from_views(rows)

    def test_reject_shear_reflection_and_nan(self):
        for value in (-1.0, np.nan, 2.0):
            with self.assertRaises(ValueError):
                rigid(np.diag([1.0, value, 1.0, 1.0]))

    def test_stamp_interpolation_by_joint_name(self):
        names = [n for group in BUS.values() for n in group][::-1]
        before = np.c_[np.full(16, 1e9), np.arange(16) / 100]
        after = before + np.array([100e6, 0.0004])
        q = at_exposure(names, before, after, 1.025e9)
        self.assertAlmostEqual(q[names[11]], 0.1101)
        for wrong in [after + [200e6, 0], after + [0, 0.01], after + [0, np.nan]]:
            with self.assertRaises(ValueError):
                at_exposure(names, before, wrong, 1.025e9)
        with self.assertRaises(ValueError):
            at_exposure(names, before, after, 1.2e9)
        with self.assertRaises(ValueError):
            at_exposure(names[:-1] + names[:1], before, after, 1.025e9)

    def test_wrong_device_and_cross_camera_skew(self):
        d = {"camera1_serial": "wrong"}
        with self.assertRaisesRegex(ValueError, "physical camera"):
            decode(d, "camera1")
        d.update(
            camera1_serial=CAMERAS["camera1"],
            camera1_stamps=np.full(3, 100_000_000),
            fixed_left_stamps=np.full(3, 200_000_000),
        )
        with self.assertRaisesRegex(ValueError, "unsynchronized"):
            decode(d, "camera1")


class Perception(unittest.TestCase):
    def test_stale_changed_and_live_latch(self):
        frame = np.zeros((180, 320, 3), "u1")
        d = {
            "a_stamps": [100_000_000],
            "a_rgb_ns": [160_000_000, 220_000_000, 280_000_000],
            "a_jpeg": encoded(frame),
            **{f"a_rgb_{i}": encoded(frame) for i in range(3)},
        }
        self.assertFalse(rgb_guard(d, "a")["hold"])
        self.assertTrue(rgb_guard(dict(d, a_live_hold=True), "a")["hold"])
        frame[80:100, 45:65] = 230
        self.assertTrue(rgb_guard(dict(d, a_rgb_1=encoded(frame)), "a")["hold"])
        d["a_rgb_ns"][-1] += 300_000_000
        self.assertTrue(rgb_guard(d, "a")["hold"])
        d["a_rgb_ns"][1] = d["a_rgb_ns"][0]
        with self.assertRaises(ValueError):
            rgb_guard(d, "a")

    def test_same_print_in_wrong_location_rejected(self):
        depth = np.full((100, 100), 0.55)
        view = (None, depth, np.array([[140.0, 0, 50], [0, 140.0, 50], [0, 0, 1.0]]))
        quad = np.array([[15.0, 10], [75, 10], [75, 80], [15, 80]])
        match = check_reference(view, view, quad, quad, np.eye(4))
        self.assertEqual(match["p80_mm"], 0.0)
        with self.assertRaisesRegex(ValueError, "do not agree"):
            check_reference(view, view, quad, quad + 12, np.eye(4))
        with self.assertRaisesRegex(ValueError, "common print depth"):
            check_reference(view, (None, depth * 0, view[2]), quad, quad, np.eye(4))

    def test_blank_print_holds(self):
        with self.assertRaises(ValueError):
            printed_face(np.zeros((360, 640, 3), "u1"))

    def test_reference_never_target_and_holes_excluded(self):
        scene = dict(
            visible_bounds_m=[[0.23, -0.20], [0.395, 0.15]],
            deck_z_m=0.11,
            occupied_center_m=[0.38, -0.07, 0.25],
            occupied_front_m=0.35,
        )
        choices = list(slots(scene))
        self.assertGreater(len(choices), 0)
        self.assertLessEqual(max(slot[0] for slot in choices), 0.305)
        x, y, _ = choices[0]
        grid = np.mgrid[x - 0.019 : x + 0.019 : 20j, y - 0.074 : y + 0.074 : 40j].reshape(2, -1).T
        self.assertTrue(support(grid, choices[0]))
        self.assertFalse(support(grid[grid[:, 1] < y + 0.03], choices[0]))

    def test_observed_foreground(self):
        mask = np.zeros((20, 30), bool)
        mask[2:10, 10:15] = True
        mask[14, 10] = True
        xyz = np.c_[np.indices(mask.shape).reshape(2, -1).T / 100, np.full(mask.size, 0.2)]
        bounds = components(mask, xyz)
        self.assertEqual(len(bounds), 1)
        np.testing.assert_allclose(bounds[0][0], [0.017, 0.097, 0.197])
        np.testing.assert_allclose(bounds[0][1], [0.093, 0.143, 0.203])


class Preview(unittest.TestCase):
    def test_interpolation_and_bounded_acceleration(self):
        path = np.array([[0.0] * 7, [0.5] * 7, [-0.2] * 7])
        samples = np.array(list(dense(path)))
        np.testing.assert_array_equal(samples[0], path[0])
        np.testing.assert_allclose(samples[-1], path[-1])
        self.assertLessEqual(abs(np.diff(samples, axis=0)).sum(axis=1).max(), 0.0350001)
        self.assertLess(timing(path, 0.609), timing(path, 0.203))
        self.assertGreater(timing(path, 0.812), timing(path, 0.203) / 4)

    def test_no_actuation_mode_or_implicit_encoder_refresh(self):
        with patch.object(station, "acquire") as acquire, patch("sys.stderr"):
            for args in [
                ["run"],
                ["scan", "--plan"],
                ["scan", "--challenge"],
                ["scan", "--seconds", "nan"],
                ["survey"],
            ]:
                with patch("sys.argv", ["single-pouch", *args]), self.assertRaises(SystemExit):
                    main()
            acquire.assert_not_called()

    def test_left_must_lift_and_right_must_stay(self):
        q = {n: 0.0 for n in (*ARM["right"], FINGER)}
        raised = pose(np.eye(3), [0.0, 0.0, 0.16])
        self.assertAlmostEqual(lift_check((q, np.eye(4)), (q, raised))["hand_lift_m"], 0.16)
        with self.assertRaises(ValueError):
            lift_check((q, np.eye(4)), (q, np.eye(4)))
        with self.assertRaises(ValueError):
            lift_check((q, np.eye(4)), ({**q, ARM["right"][0]: 0.09}, raised))

    def test_forecast_uses_raised_left_for_all_right_queries(self):
        task = Mock(req={}, count=0, q=dict.fromkeys(ARM["left"], 0.0))
        task.view.return_value = {"path": [[0.0] * 7, [0.3] * 7]}
        seen = []

        def record():
            seen.append(list(task.q.values()))
            return {}

        task.pickup.side_effect = task.transfer.side_effect = record
        result = sequence(task)
        self.assertEqual(seen, [[0.3] * 7, [0.3] * 7])
        self.assertTrue(result["observation_after_lift_required"])
        self.assertEqual(result["stages"][:2], ["left_view", "observe_again"])

    def test_failed_view_or_pickup_blocks_transfer(self):
        task = Mock(req={}, count=0, q={})
        task.view.return_value = {"hold": ["occluded"]}
        sequence(task)
        task.pickup.assert_not_called()
        task.transfer.assert_not_called()
        task.view.return_value = {"path": [[0.1] * 7]}
        task.pickup.return_value = {"hold": ["blocked"]}
        sequence(task)
        task.transfer.assert_not_called()

    def test_actual_raised_measurement_replaces_forecast(self):
        task = Mock(
            req={"measured_raised_view": {"hand_lift_m": 0.13}},
            count=0,
            q=dict.fromkeys(ARM["left"], 0.2),
        )
        task.pickup.return_value = {"checked": ["lift"]}
        result = sequence(task)
        self.assertEqual(result["left_for_right_planning"], dict.fromkeys(ARM["left"], 0.2))
        self.assertFalse(result["observation_after_lift_required"])
        task.view.assert_not_called()
        task.transfer.assert_called_once()

    def test_unattended_or_cancelled_survey_never_queries_hardware(self):
        with patch.object(station, "acquire") as acquire, patch("sys.stdin.isatty", return_value=False):
            with self.assertRaises(ValueError):
                survey_start(Path("."))
            acquire.assert_not_called()
        with (
            patch.object(station, "acquire") as acquire,
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.print"),
            patch("builtins.input", return_value="NO"),
        ):
            with self.assertRaises(ValueError):
                survey_start(Path("."))
            acquire.assert_not_called()

    def test_replay_fails_closed_without_ssh(self):
        with (
            TemporaryDirectory() as root,
            patch.object(station, "acquire") as acquire,
            patch("builtins.print"),
        ):
            out = Path(root) / "check"
            with patch("sys.argv", ["single-pouch", "replay", root, "--out", str(out)]):
                self.assertEqual(main(), 2)
            acquire.assert_not_called()
            report = json.loads((out / "report.json").read_text())
            self.assertFalse(report["motion_authority"])
            self.assertFalse(report["release"])
            self.assertIn("error", report)


if __name__ == "__main__":
    unittest.main()
