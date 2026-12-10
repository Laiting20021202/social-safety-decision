"""Reproduce supported shoulder, elbow and wrist starts without hardware."""

import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import numpy as np

from active.prepare import SupportRecheck, supported_observation
from active.recovery import align, check_sweep
from route import (
    ACTIVE_CORRECTION_TRAVEL,
    ACTIVE_MAX_OFFSET,
    ENCODER_TICK,
    JOINTS,
    active_rest_target,
    joint_limits,
    require_recovery_evidence,
    supported_arm_command,
)
from single.planner import NAMES, Planning
from test_active_encoder import HI, J3, STAMP, XML, scan

LEFT = 1.5833142595559622
RIGHT = 1.571107042038605
J5 = "openarm_right_joint5"
J4 = "openarm_right_joint4"
ELBOW_SCAN = -0.0020981155107957505
ELBOW_LIVE = -0.0024795910582131597


class SupportedFixture:
    def __init__(self, left=LEFT, right=RIGHT, elbow=0.):
        model = ElementTree.fromstring(XML)
        model.find(f"./joint[@name='{J4}']/limit").set("lower", "0")
        xml = ElementTree.tostring(model, encoding="unicode")
        data = scan(left, left)
        for name in ("before", "after"):
            data[name][list(data["names"]).index(J5), 1] = right
            data[name][list(data["names"]).index(J4), 1] = elbow
        self.req = dict(
            supported_observation(data, STAMP, xml),
            active=True,
            stamp_ns=time.time_ns(),
            scene={},
        )
        self.raw = tuple(
            self.req.get("measured_joints", self.req["joints"])[n] for n in JOINTS
        )
        self.goal = tuple(self.req["joints"][n] for n in JOINTS)
        self.t = 0.0
        self.start = None
        self.positions = self.raw
        self.advance = True
        self.respond = True
        self.speed = 0.0
        self.node = NS(
            limits=joint_limits(xml),
            startup_pose=self.raw,
            start_wire_stamps=(1.0,) * 16,
            pump=self.pump,
        )
        self.player = NS(
            node=self.node,
            last_stamp=1,
            lease=NS(lamp=b"GREEN"),
            monitor=self.sample,
            scene_resumes=0,
            startup_interlock=Mock(),
            command=self.goal,
            finger=Mock(),
            arm={"left": Mock(), "right": Mock()},
        )
        for arm in self.player.arm.values():
            arm.publish.side_effect = self.sent
        self.planner = Mock()
        self.planner.request.return_value = {"motion_authority": False, "checked": 20}
        self.events = []

    def sample(self):
        return self.positions, (self.speed,) * 15

    def sent(self, msg):
        self.start = self.t

    def pump(self, dt):
        self.t += dt
        if self.advance:
            self.node.start_wire_stamps = (self.t + 1.0,) * 16
            self.player.last_stamp += 1
        if self.start is not None and self.respond:
            self.positions = tuple(
                np.array(self.raw)
                + (np.array(self.goal) - self.raw)
                * min(1.0, (self.t - self.start) / 2.0)
            )

    def run(self):
        clock = NS(monotonic=lambda: self.t, time_ns=time.time_ns)
        with (
            patch("active.recovery.time", clock),
            patch(
                "native.report",
                side_effect=lambda event, **values: self.events.append(event),
            ),
        ):
            return align(self.player, self.planner, self.req, ())

    def no_commands(self):
        for arm in self.player.arm.values():
            arm.publish.assert_not_called()
        self.player.finger.publish.assert_not_called()


class ActiveRecoveryTests(unittest.TestCase):
    def test_workstation_rechecks_withheld_supported_command(self):
        from active.hand_stop import LiftHold

        f = SupportedFixture(1.55, 1.56, ELBOW_SCAN)
        f.req.update(grasp_test=True, shelf_auto=True)
        f.node.ros_only = True
        f.node.hand_guard = NS(workstation=True, route=None)
        f.node.refresh_grasp_support = Mock(side_effect=lambda: dict(f.req, stamp_ns=time.time_ns()))
        f.player.active = NS(vision=Mock())
        f.player.wait = Mock()
        pub = f.player.arm["right"].publish
        def send(msg):
            if pub.call_count == 1:
                f.req["stamp_ns"] -= 181_000_000_000
                f.player.scene_resumes += 1
                raise LiftHold("hand entered before ROS publication")
            f.sent(msg)
        pub.side_effect = send
        self.assertEqual(f.run(), {J4})
        self.assertEqual(pub.call_count, 2)
        self.assertEqual(f.planner.request.call_count, 2)
        f.node.refresh_grasp_support.assert_called_once_with()
        self.assertEqual(f.player.active.vision.prepare_sweep.call_count, 2)
        self.assertIsNotNone(f.node.hand_guard.route)
        f.player.arm["left"].publish.assert_not_called()
        f.player.finger.publish.assert_not_called()

    def test_observed_pair_moves_only_inward_never_changes_legacy_limits(self):
        f = SupportedFixture()
        self.assertEqual(f.run(), {J3, J5})
        self.assertEqual(
            f.events, ["supported_rest_recovery", "supported_rest_recovered"]
        )
        self.assertGreaterEqual(f.t - f.start, 2.3)
        for name, side, i in ((J3, "left", 2), (J5, "right", 4)):
            pub = f.player.arm[side].publish
            pub.assert_called_once()
            msg = pub.call_args.args[0]
            self.assertEqual(msg.joint_names[i], name)
            (point,) = msg.points
            self.assertEqual(point.time_from_start.sec, 2)
            self.assertLessEqual(point.positions[i], HI - 4 * ENCODER_TICK + 1e-12)
            self.assertLessEqual(
                f.raw[JOINTS.index(name)] - point.positions[i],
                ACTIVE_CORRECTION_TRAVEL + 1e-12,
            )
        f.player.finger.publish.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, J3):
            supported_arm_command(f.raw[:-1], f.node.limits[:-1])

    def test_one_count_residual_gets_an_interior_goal_and_only_right_moves(self):
        f = SupportedFixture(left=1.5562294956893261)
        self.assertEqual(f.run(), {J5})
        f.player.arm["left"].publish.assert_not_called()
        f.player.arm["right"].publish.assert_called_once()
        self.assertAlmostEqual(f.player.command[11], HI - 0.005)
        self.assertEqual(f.player.command[-1], f.raw[-1])

    def test_shelf_auto_only_previews_two_small_negative_elbow_samples(self):
        model = ElementTree.fromstring(XML)
        model.find(f"./joint[@name='{J4}']/limit").set("lower", "0")
        xml = ElementTree.tostring(model, encoding="unicode")
        data = scan(1.55, 1.55)
        i = list(data["names"]).index(J4)
        for a, b in ((-.002501, ELBOW_SCAN), (-.0002, .0006), (.0006, -.0002)):
            data["before"][i, 1], data["after"][i, 1] = a, b
            with self.assertRaisesRegex(SupportRecheck, f"右肘 J4.*{a:.6f} / {b:.6f}"):
                supported_observation(data, STAMP, xml, shelf_auto=True)
            self.assertIn(J4, supported_observation(data, STAMP, xml)["support_recovery"]["joints"])
        for a, b in ((ELBOW_SCAN, ELBOW_SCAN), (-.0025, ELBOW_LIVE), (-.001335, -.001335)):
            data["before"][i, 1], data["after"][i, 1] = a, b
            start = supported_observation(data, STAMP, xml, shelf_auto=True)
            self.assertLess(start["measured_joints"][J4], 0)
            self.assertGreater(start["joints"][J4], 0)
            self.assertIs(start["support_recovery"]["motion_authority"], False)
        for q in (0., .010109102006561344):
            data["before"][i, 1] = data["after"][i, 1] = q
            start = supported_observation(data, STAMP, xml, shelf_auto=True)
            self.assertEqual(start["joints"][J4], q)
            self.assertNotIn("support_recovery", start)

    def test_shelf_auto_elbow_drift_blocks_driver_and_green_correction(self):
        from startup_feedback import check_startup

        f = SupportedFixture(1.55, 1.56)
        f.req["shelf_auto"] = True
        samples = {n: (time.time(), v, 0, None) for n, v in f.req["joints"].items()}
        check_startup(samples, f.node.limits, f.req)
        samples[J4] = (time.time(), ELBOW_SCAN, 0, None)
        with self.assertRaisesRegex(RuntimeError, "右肘 J4"):
            check_startup(samples, f.node.limits, f.req)
        i = JOINTS.index(J4)
        f.positions = (*f.raw[:i], ELBOW_LIVE, *f.raw[i+1:])
        with self.assertRaisesRegex(RuntimeError, "右肘 J4"):
            f.run()
        f.planner.request.assert_not_called()
        f.no_commands()

    def test_shelf_auto_revalidates_both_samples_and_live_elbow_before_enable(self):
        from startup_feedback import check_startup

        f = SupportedFixture(1.55, 1.56, ELBOW_SCAN)
        f.req["shelf_auto"] = True
        samples = {n: (time.time(), v, 0, None) for n, v in f.req["measured_joints"].items()}
        samples[J4] = (time.time(), ELBOW_LIVE, 0, None)
        check_startup(samples, f.node.limits, f.req)
        record = f.req["support_recovery"]["joints"][J4]
        for key, value in (("before_rad", 0.), ("after_rad", -.003), ("after_rad", float("nan"))):
            with patch.dict(record, {key: value}), self.assertRaisesRegex(RuntimeError, "右肘 J4"):
                check_startup(samples, f.node.limits, f.req)
        samples[J4] = (time.time(), -.0026, 0, None)
        with self.assertRaisesRegex(RuntimeError, "右肘 J4"):
            check_startup(samples, f.node.limits, f.req)

    def test_shelf_auto_logged_stall_holds_after_one_command(self):
        f = SupportedFixture(1.55, 1.56, -.0013351644159609322)
        f.req["shelf_auto"] = True
        f.respond = False
        with self.assertRaisesRegex(RuntimeError, "右肘仍低於下限"):
            f.run()
        f.player.arm["right"].publish.assert_called_once()
        f.player.arm["left"].publish.assert_not_called()
        f.player.finger.publish.assert_not_called()
        self.assertNotIn("supported_rest_recovered", f.events)

    def test_shelf_auto_elbow_dips_one_tick_during_other_joint_sweep(self):
        f = SupportedFixture(1.55, elbow=ELBOW_SCAN)
        f.req["shelf_auto"] = True
        i = JOINTS.index(J4)
        # Already in range when the sweep for J5 begins, then dips below again.
        f.positions = (*f.raw[:i], 0., *f.raw[i+1:])

        def drift(*args):
            f.positions = (*f.raw[:i], -ENCODER_TICK, *f.raw[i+1:])
            return {"motion_authority": False, "checked": 20}

        f.planner.request.side_effect = drift
        with self.assertRaisesRegex(RuntimeError, "右肘 J4"):
            f.run()
        f.no_commands()

    def test_right_elbow_goal_is_recomputed_at_handover_with_one_tick_reserved(self):
        f = SupportedFixture(1.55, 1.56, ELBOW_SCAN)
        f.req["shelf_auto"] = True
        i = JOINTS.index(J4)
        self.assertEqual(f.raw[i], ELBOW_SCAN)
        self.assertAlmostEqual(f.goal[i], .01235)
        f.raw = f.positions = f.node.startup_pose = (*f.raw[:i], ELBOW_LIVE, *f.raw[i+1:])
        # Simulate an in-range measurement with residual following error.
        f.goal = (*f.goal[:i], .0036240177004653873, *f.goal[i+1:])
        self.assertEqual(f.run(), {J4})
        checked = f.planner.request.call_args.args[0]
        self.assertEqual(checked["q"], f.raw)
        target = ELBOW_LIVE + ACTIVE_CORRECTION_TRAVEL
        self.assertAlmostEqual(checked["goal"][i], target)
        f.player.arm["right"].publish.assert_called_once()
        msg = f.player.arm["right"].publish.call_args.args[0]
        point, = msg.points
        self.assertEqual(point.time_from_start.sec, 2)
        self.assertAlmostEqual(point.positions[3], target)
        self.assertEqual(tuple(point.positions), checked["goal"][7:14])
        f.player.arm["left"].publish.assert_not_called()
        f.player.finger.publish.assert_not_called()
        self.assertGreaterEqual(f.t - f.start, 2.3)

    def test_right_elbow_one_count_response_still_stops_without_retry(self):
        f = SupportedFixture(1.55, 1.56, ELBOW_LIVE)
        i = JOINTS.index(J4)
        f.goal = (*f.goal[:i], ELBOW_SCAN, *f.goal[i+1:])
        with self.assertRaisesRegex(RuntimeError, "右肘仍低於下限"):
            f.run()
        self.assertNotIn("supported_rest_recovered", f.events)
        f.player.arm["right"].publish.assert_called_once()
        f.player.arm["left"].publish.assert_not_called()
        f.player.finger.publish.assert_not_called()

    def test_elbow_change_only_applies_to_small_negative_active_starts(self):
        i = JOINTS.index(J4)
        f = SupportedFixture(1.55, 1.56, ELBOW_SCAN)
        limits = f.node.limits[:-1]
        self.assertEqual(supported_arm_command(f.raw[:-1], limits)[i], 0.)
        for raw, expected in ((0., 0.), (.009, .009), (-.003, .005)):
            pose = list(f.raw[:-1])
            pose[i] = raw
            self.assertAlmostEqual(active_rest_target(pose, limits)[i], expected)

    def test_right_motor_frozen_at_logged_value_never_reports_recovered(self):
        f = SupportedFixture(left=1.5562294956893261)
        f.respond = False
        with self.assertRaisesRegex(RuntimeError, "openarm_right_joint5.*1.571107"):
            f.run()
        f.player.arm["right"].publish.assert_called_once()
        self.assertNotIn("supported_rest_recovered", f.events)

    def test_no_travel_for_normal_start(self):
        f = SupportedFixture(left=1.55, right=1.56)
        self.assertFalse(f.run())
        f.no_commands()
        f.planner.request.assert_not_called()

    def test_pre_driver_gate_uses_matching_disabled_samples_only_for_active(self):
        from startup_feedback import check_startup

        f = SupportedFixture()
        samples = {
            n: (time.time(), v, 0, None) for n, v in f.req["measured_joints"].items()
        }
        check_startup(samples, f.node.limits, f.req)
        with self.assertRaisesRegex(RuntimeError, J3):
            check_startup(samples, f.node.limits)
        for change in ({"stamp_ns": 0}, {"active": False}, {"support_recovery": {}}):
            with self.assertRaises(RuntimeError):
                check_startup(samples, f.node.limits, dict(f.req, **change))
        samples[J5] = (time.time(), RIGHT, 1, None)
        with self.assertRaisesRegex(RuntimeError, "drive state"):
            check_startup(samples, f.node.limits, f.req)

    def test_larger_offset_needs_both_matching_observations(self):
        for key in ("before_rad", "after_rad"):
            f = SupportedFixture()
            f.req["support_recovery"]["joints"][J3][key] = HI
            with self.assertRaisesRegex(RuntimeError, J3):
                f.run()
            f.no_commands()
        f = SupportedFixture()
        with self.assertRaisesRegex(RuntimeError, J3):
            require_recovery_evidence(f.raw[:-1], f.node.limits[:-1], {})
        for sign in (-1, 1):
            bad = list(f.raw[:-1])
            bad[2] = sign * (HI + ACTIVE_MAX_OFFSET + 1e-6)
            with self.assertRaisesRegex(RuntimeError, J3):
                active_rest_target(bad, f.node.limits[:-1])

    def test_red_stale_stopped_stream_speed_or_expired_scene_blocks_every_publish(self):
        for reason in (
            "red",
            "stale",
            "moving",
            "expired",
            "support",
            "nonfinite",
            "collision",
            "no_evidence",
        ):
            with self.subTest(reason=reason):
                f = SupportedFixture()
                if reason == "red":
                    f.player.lease.lamp = b"RED"
                if reason == "stale":
                    f.advance = False
                if reason == "moving":
                    f.speed = 0.13
                if reason == "expired":
                    f.req["stamp_ns"] = 0
                if reason == "support":
                    f.positions = (0.21, *f.raw[1:])
                if reason == "nonfinite":
                    f.positions = (float("nan"), *f.raw[1:])
                if reason == "collision":
                    f.planner.request.side_effect = ValueError("collision")
                if reason == "no_evidence":
                    f.planner.request.return_value = {
                        "motion_authority": False,
                        "checked": 0,
                    }
                with self.assertRaises((ValueError, RuntimeError)):
                    f.run()
                f.no_commands()

    def test_interrupted_check_is_discarded_before_publishing(self):
        f = SupportedFixture()

        def reply(cmd, poll):
            if f.planner.request.call_count == 1:
                f.player.scene_resumes += 1
                self.assertTrue(poll())
                f.no_commands()
            return {"motion_authority": False, "checked": 18}

        f.planner.request.side_effect = reply
        self.assertEqual(f.run(), {J3, J5})
        self.assertEqual(f.planner.request.call_count, 2)
        self.assertEqual(f.player.arm["right"].publish.call_count, 1)

    def test_new_readings_required_through_settling(self):
        f = SupportedFixture()
        f.player.arm["right"].publish.side_effect = lambda msg: setattr(
            f, "advance", False
        )
        with self.assertRaisesRegex(RuntimeError, "期限"):
            f.run()
        self.assertNotIn("supported_rest_recovered", f.events)

    def test_sweep_checks_raw_endpoint_and_independent_arm_progress(self):
        f = SupportedFixture()
        t = Planning.__new__(Planning)
        t.req = f.req
        t.limits = np.asarray(
            [(-HI, HI) if "finger" not in name else (0.0, 0.044) for name in NAMES]
        )
        t.q = f.req["joints"].copy()
        t.update = Mock()
        seen = []

        def check(state):
            d = dict(zip(state.joint_state.name, state.joint_state.position))
            seen.append((d[J3], d[J5]))
            return True

        t.check_state = check
        result = check_sweep(t, f.raw, f.goal)
        self.assertEqual(result["checked"], len(seen))
        self.assertFalse(result["motion_authority"])
        np.testing.assert_allclose(seen[0], (LEFT, RIGHT))
        np.testing.assert_allclose(seen[-1], (f.goal[2], f.goal[11]))
        self.assertIn((f.goal[2], RIGHT), seen)
        self.assertIn((LEFT, f.goal[11]), seen)
        self.assertEqual(t.q, f.req["joints"])
        t.check_state = Mock(side_effect=[True, False])
        t.failure = "openarm_body_link0/wrist_camera"
        with self.assertRaisesRegex(ValueError, "wrist_camera"):
            check_sweep(t, f.raw, f.goal)
        self.assertEqual(t.q, f.req["joints"])
        t.update.assert_called_with(f.req["scene"])
        for i in (2, 7, 11, 14):
            altered = list(f.goal)
            altered[i] += 0.001
            with self.assertRaisesRegex(ValueError, "endpoint"):
                check_sweep(t, f.raw, altered)
