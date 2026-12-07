"""Bounded RGB corrections must validate and preserve native continuation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from sim3d.stock_scene import Stock
from sim3d.support_recovery import SupportRecovery, correction_path


class CartesianArm:
    lower = np.full(7, -2.0)
    upper = np.full(7, 2.0)

    def fk(self, q):
        result = np.eye(4)
        result[:3, 3] = q[:3]
        return result

    def ik(self, xyz, rotation, seed):
        result = seed.copy()
        result[:3] = xyz
        return result


def outline(gap=0.0045, bottom=0.1):
    return np.array(
        [
            [0.5 - gap + x, y, bottom + z]
            for x in (-0.04, 0.0)
            for y in (-0.05, 0.05)
            for z in (0.0, 0.168)
        ]
    )


class RecoveryTests(unittest.TestCase):
    def test_backing_acquisition_checks_a_separate_stationary_right_arm(self):
        stock = object.__new__(Stock)
        q = np.arange(16, dtype=float) / 1000
        stock.joints = q.copy
        stock.prepare_phase = Mock()
        self.assertTrue(stock.request_rgb_view(np.eye(4), "repair_backing", 0, True))
        args, kwargs = stock.prepare_phase.call_args
        self.assertEqual(args[0], "observe_backing")
        np.testing.assert_array_equal(args[1], np.tile(q[7:14], (2, 1)))
        self.assertEqual(args[2], q[14])
        self.assertEqual(kwargs, {"loaded": True})

    def test_sample_binds_phase_and_older_rgb_source_without_refreshing_it(self):
        for present in (False, True):
            with (
                self.subTest(present=present),
                tempfile.TemporaryDirectory() as directory,
            ):
                source = (
                    {
                        "source_tick": 85,
                        "source_rgb_array_sha256": ["a" * 64, "b" * 64],
                        "source_rgb_pose": np.eye(4),
                        "source_tool_pose": np.eye(4),
                    }
                    if present
                    else None
                )
                stock = object.__new__(Stock)
                stock.folder = Path(directory)
                stock.render = stock.wrist_render = lambda: None
                measured = np.zeros(16)
                measured[14] = 0.018090522
                stock.joints = measured.copy
                stock.previous_probe = 0
                stock.gate = SimpleNamespace(seq=0, mode="dual-audit")
                stock.plan = {"nominal": np.zeros(7)}
                stock.last_score, stock.selected_score = 12, 12
                stock.lab = SimpleNamespace(HZ=120)
                camera = SimpleNamespace(
                    prim_path="camera",
                    get_rgba=lambda: np.zeros((6, 8, 4), np.uint8),
                    get_intrinsics_matrix=lambda: np.eye(3),
                )
                stock.t = SimpleNamespace(
                    tick=100,
                    phase="repair_backing",
                    bag=0,
                    packets=[
                        SimpleNamespace(
                            state=lambda: (),
                            asset=SimpleNamespace(boundary=lambda: outline()),
                        )
                    ],
                    chest=camera,
                    side=camera,
                    axial_depth={"camera": SimpleNamespace(get_data=lambda: None)},
                    film_observer=SimpleNamespace(last_held_fit=source),
                    tool_from_film=np.eye(4),
                    fixture={"chest_base_from_optical": np.eye(4)},
                )
                stock.avatar_pose, stock.mount = np.eye(4), None
                proposal = np.tile(np.r_[np.zeros(7), 0.0025], (2, 1))
                stock.submit(measured, None, proposal, loaded=True, observer=True)
                with np.load(stock.folder / "sample-001.npz") as sample:
                    np.testing.assert_array_equal(sample["path"][:, 7], measured[14])
                    self.assertNotIn("payload_boundary_m", sample.files)
                    self.assertEqual(str(sample["phase"]), "repair_backing")
                    self.assertEqual(int(sample["tick"]), 100)
                    record = json.loads(str(sample["held_source_json"]))
                np.testing.assert_array_equal(proposal[:, 7], 0.0025)
                audit = stock.folder / "audit/sample-001.npz"
                self.assertEqual(audit.is_file(), present)
                if present:
                    with np.load(audit) as scored:
                        self.assertEqual(int(scored["payload_tick"]), 100)
                        np.testing.assert_array_equal(
                            scored["payload_boundary_m"], outline()
                        )
                    self.assertEqual(record["source_tick"], 85)
                    self.assertEqual(
                        record["source_rgb_array_sha256"],
                        source["source_rgb_array_sha256"],
                    )
                    np.testing.assert_array_equal(
                        record["source_rgb_pose"], source["source_rgb_pose"]
                    )
                    self.assertIsInstance(source["source_rgb_pose"], np.ndarray)
                else:
                    self.assertEqual(record, {})

    def setup_recovery(self, *, response=True, bottom=0.1):
        arm, q = CartesianArm(), np.zeros(7)
        events, observations = [], []

        def surface(phase):
            observations.append(phase)
            points = outline(bottom=bottom) + (q[:3] if response else 0)
            return points, points.mean(axis=0), np.eye(3), [1, 0, 0], 0.5, 0.1, 0.5

        check = Mock(return_value={"right_path_checks": 401})
        recovery = SupportRecovery(arm, surface, lambda: q.copy(), check, events.append)
        return recovery, q, check, events, observations

    def test_run6_residual_gets_small_fixed_orientation_step(self):
        arm = CartesianArm()
        path, report = correction_path(arm, np.zeros(7), outline(), [1, 0, 0], 0.5)
        np.testing.assert_allclose(path[-1, :3], [0.002, 0, 0])
        self.assertAlmostEqual(report["backing_gap_m"], 0.0045)
        self.assertEqual(report["maximum_gap_m"], 0.003)
        self.assertFalse(report["route_clearance_claim"])

    def test_previous_pouch_tilt_does_not_press_into_deck(self):
        normal = np.array([0.906, -0.008, -0.423])
        normal /= np.linalg.norm(normal)
        points = outline()
        offset = np.quantile(points @ normal, 0.965) + 0.0045
        path, report = correction_path(
            CartesianArm(), np.zeros(7), points, normal, offset
        )
        delta = path[-1, :3]
        self.assertAlmostEqual(np.linalg.norm(delta), 0.002)
        self.assertEqual(delta[2], 0)
        self.assertGreater(delta @ normal, 0)
        np.testing.assert_allclose(delta, report["translation_m"])

    def test_ready_does_not_generate_motion_or_relax_threshold(self):
        path, report = correction_path(
            CartesianArm(), np.zeros(7), outline(0.0029), [1, 0, 0], 0.5
        )
        self.assertIsNone(path)
        self.assertTrue(report["backing_ready"])
        path, _ = correction_path(
            CartesianArm(), np.zeros(7), outline(0.0031), [1, 0, 0], 0.5
        )
        self.assertIsNotNone(path)

    def test_failed_ik_cannot_be_checked_or_executed(self):
        arm = CartesianArm()
        arm.ik = lambda _xyz, _rotation, seed: seed
        with self.assertRaisesRegex(ValueError, "cannot preserve"):
            correction_path(arm, np.zeros(7), outline(), [1, 0, 0], 0.5)

    def test_ik_step_shrinks_without_relaxing_pose_accuracy(self):
        arm = CartesianArm()
        original = arm.ik

        def limited(xyz, rotation, seed):
            q = original(xyz, rotation, seed)
            if xyz[0] > 0.001:
                q[0] = 0.001
            return q

        arm.ik = limited
        path, report = correction_path(arm, np.zeros(7), outline(), [1, 0, 0], 0.5)
        self.assertAlmostEqual(path[-1, 0], 0.001)
        self.assertEqual(len(report["ik_step_backoff"]), 1)
        self.assertLessEqual(report["maximum_ik_position_error_m"], 0.0003)

    def test_step_is_checked_then_new_rgb_confirms_before_continuing(self):
        recovery, q, check, events, observations = self.setup_recovery()
        original = np.zeros((5, 7))
        iterator = recovery.after(original, 0.001)
        phase, path, _, duration = next(iterator)
        self.assertEqual(phase, "repair_backing")
        self.assertEqual(check.call_count, 1)
        self.assertEqual(len(observations), 1)
        self.assertEqual(duration, 0.65)
        q[:] = path[-1]
        with self.assertRaises(StopIteration):
            next(iterator)
        self.assertEqual(observations, ["repair_backing"] * 2)
        np.testing.assert_array_equal(original[-1], q)
        self.assertTrue(events[-1]["backing_ready"])

    def test_collision_rejection_never_yields_or_mutates_continuation(self):
        recovery, _, check, events, _ = self.setup_recovery()
        check.side_effect = ValueError("fixture/right_hand collision")
        original = np.zeros((5, 7))
        with self.assertRaisesRegex(ValueError, "fixture/right_hand"):
            next(recovery.after(original, 0.001))
        self.assertEqual(events[-1]["event"], "backing_recovery_blocked")
        np.testing.assert_array_equal(original, 0)

    def test_unchanged_visual_residual_exhausts_three_steps_not_infinite_retry(self):
        recovery, q, check, _, observations = self.setup_recovery(response=False)
        iterator = recovery.after(np.zeros((5, 7)), 0.001)
        for _ in range(3):
            _, path, _, _ = next(iterator)
            q[:] = path[-1]
        with self.assertRaisesRegex(ValueError, "exhausted 3 checked steps"):
            next(iterator)
        self.assertEqual(check.call_count, 3)
        self.assertEqual(len(observations), 4)
        self.assertAlmostEqual(recovery.distance, 0.006)

    def test_moving_right_start_after_validation_cannot_execute(self):
        recovery, q, check, _, _ = self.setup_recovery()
        check.side_effect = lambda *_: q.__setitem__(0, 0.0006)
        with self.assertRaisesRegex(ValueError, "start moved"):
            next(recovery.after(np.zeros((5, 7)), 0.001))

    def test_vertical_residual_defers_to_existing_bottom_loop(self):
        recovery, _, check, _, _ = self.setup_recovery(bottom=0.12)
        self.assertEqual(list(recovery.after(np.zeros((5, 7)), 0.001)), [])
        check.assert_not_called()

    def test_stock_native_open_and_withdraw_use_corrected_measured_endpoint(self):
        recovery, q, check, events, _ = self.setup_recovery()
        native_paths, played_paths = [], []

        def native(*_args, **_kwargs):
            for _ in range(2):
                path = np.tile(q.copy(), (5, 1))
                native_paths.append(path)
                yield "brace_before_open", path, 0.001, 1.4
                qb = path[-1]
            yield "open", qb[None, :], 0.04, 1.4
            yield "withdraw", np.array([qb, qb + 0.001]), 0.04, 1.0

        stock = object.__new__(Stock)
        stock.lab = SimpleNamespace(
            phases=native,
            reference=lambda path: (
                lambda u: np.array(
                    [
                        np.interp(u, np.linspace(0, 1, len(path)), path[:, j])
                        for j in range(7)
                    ]
                )
            ),
        )
        stock.t = SimpleNamespace(
            step=None, film_observer=None, q=np.array([0.0012, 0.0012]), grip=[0, 1]
        )
        stock.prepare_phase = lambda _phase, path, grip, **_kw: check(path, grip)
        stock.record_support_recovery = events.append
        stock.loaded = True
        stock.install()
        actual = []
        for phase, path, _grip, _seconds in stock.lab.phases(
            None,
            recovery.arm,
            q.copy(),
            None,
            None,
            0,
            recovery.surface,
            None,
            supported=True,
            measured_joints=recovery.read,
        ):
            actual.append(phase)
            if phase == "brace_before_open":
                played_paths.append(path)
            if phase == "repair_backing":
                self.assertAlmostEqual(_grip, 0.0012)
            if phase in ("open", "withdraw"):
                self.assertAlmostEqual(path[0, 0], 0.002)
            q[:] = path[-1]
        self.assertEqual(
            actual, ["brace_before_open"] * 2 + ["repair_backing", "open", "withdraw"]
        )
        self.assertEqual(check.call_count, 1)
        self.assertEqual(native_paths[-1][-1, 0], 0.002)
        self.assertEqual(played_paths[-1][-1, 0], 0.0)
        self.assertIsNone(stock.proposal)


if __name__ == "__main__":
    unittest.main()
