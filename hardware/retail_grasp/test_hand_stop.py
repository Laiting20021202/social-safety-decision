"""Exercise the native Player's actual send boundary without a ROS graph."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from active.hand_stop import SERIALS, Guard, HandStop, relay, validate
from motion import Player


class HandStopTests(unittest.TestCase):
    def setUp(self):
        self.run = "/tmp/openarm-hand-rgb-12345678"
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        swap = patch("active.hand_stop.state_path", return_value=self.path)
        swap.start()
        self.addCleanup(swap.stop)
        now = time.time_ns()
        self.row = {
            "run": self.run,
            "serials": SERIALS,
            "stamps": [now - 12345678, now],
            "veto": False,
        }
        self.guard = Guard(self.run)
        self.raw = [Mock(), Mock(), Mock()]
        node = SimpleNamespace(
            mock=True,
            hand_guard=self.guard,
            create_publisher=Mock(side_effect=self.raw),
        )
        self.player = Player(node, [0.0] * 15)

    def put(self, **updates):
        self.path.write_text(json.dumps({**self.row, **updates}))

    def test_grasp_test_status_only_changes_at_threat_and_resumed_publication(self):
        from active.hand_stop import LiftHold
        from unittest.mock import call

        guard = self.guard
        guard.grasp_test = guard.stop_only = guard.auto_resume = guard.polling_transit = True
        evidence = []
        guard.hand_status = Mock(side_effect=lambda _: evidence.append(guard.status_sample))
        guard.route = Mock()
        guard.route.hand_intersection.return_value = None
        guard.pose = (0.,) * 15
        self.put(hands=[[15, 25, 35, 45]])
        self.player.finger.publish("hand outside route")
        guard.hand_status.assert_not_called()

        guard.route.hand_intersection.return_value = ("measured", "openarm_right_hand")
        guard.checked = None
        with self.assertRaises(LiftHold):
            self.player.finger.publish("blocked")
        self.player.finger.publisher.publish.assert_called_once_with("hand outside route")
        guard.hand_status.assert_called_once_with(True)

        self.put(hands=[])
        guard.check()
        self.assertEqual(evidence[0]["hands"], [[15, 25, 35, 45]])
        self.assertEqual(guard.status_sample["hands"], [])
        self.assertTrue(guard.paused)
        guard.paused = False  # The clearance loop has revalidated the stopped pose.
        self.player.finger.publish("resumed")
        self.assertEqual(guard.hand_status.call_args_list, [call(True), call(False)])

    def test_shelf_stop_predicts_entry_and_never_resumes_or_detours(self):
        from active.sweep import RouteSweep
        from single.hand_tracks import Tracks
        from test_active_sweep import SweptVolume, at

        f = SweptVolume()
        f.setUp()
        g = self.guard
        g.stop_only = g.polling_transit = True
        g.route = RouteSweep(f.project, f.chest, [at(0), at(.39)], False)
        g.pose = tuple(at(0))
        track = Tracks()
        t = self.row["stamps"][1]
        def hand(x, stamp):
            return track.update(stamp, [[x, 170, x + 20, 190]], horizon=1.15)[0]["rect"]
        self.put(hands=[hand(20, t)])
        g.check()
        self.assertTrue(g.present and not g.conflict)
        self.put(hands=[hand(60, t + 100_000_000)])
        with self.assertRaisesRegex(HandStop, "enters route"):
            g.check()
        self.put()
        with self.assertRaises(HandStop):
            self.player.finger.publish("blocked")
        self.assertFalse(g.paused or g.detour_ready())
        self.player.finger.publisher.publish.assert_not_called()

    def test_stopped_projection_keeps_hold_but_drift_and_metric_contact_latch(self):
        g = self.guard
        g.pose = (0.,) * 15
        g.stop_only = g.polling_transit = g.auto_resume = g.paused = True
        hit = ("measured", "carried_pouch", (10, 20, 30, 40))
        with self.assertRaises(HandStop):
            g.interrupt(hit, "moving", projection=True)
        g.confirm_hold(True)
        g.interrupt(hit, "projected", projection=True)
        self.assertTrue(g.paused and g.conflict)
        with self.assertRaisesRegex(HandStop, "metric"):
            g.interrupt(hit, "metric")
        g.pose = (.006,) + (0.,) * 14
        with self.assertRaisesRegex(HandStop, "drift"):
            g.interrupt(hit, "projected", projection=True)

    def test_wrist_print_ambiguity_brakes_and_cannot_clear_itself(self):
        g = self.guard
        g.pose = (0.,) * 15
        g.stop_only = g.polling_transit = g.auto_resume = g.observer_still = True
        g.route = Mock()
        g.route.inside_print.return_value = True
        rect = [67, 69, 10, 20]
        hit = ("measured", "carried_pouch", rect)
        g.route.wrist_intersection.return_value = hit
        wrist = [[1, [1, [0.] * 16], [rect], [[[67, 69], [77, 89]] * 10 + [[72, 79], [0, 0]]]]]
        g.assess([], wrist)
        self.assertTrue(g.paused and g.conflict)
        g.assess([], [])
        self.assertTrue(g.paused)
        with self.assertRaises(HandStop):
            g.interrupt(hit, "metric")
        for chest, regions in (([rect], wrist), ([], [wrist[0][:3]]), ([], wrist * 2)):
            with self.assertRaises(HandStop):
                g.assess(chest, regions)
        g.route.inside_print.return_value = False
        with self.assertRaises(HandStop):
            g.assess([], wrist)

    def test_shelf_auto_rechecks_after_hand_disappears(self):
        self.recheck_lift([])

    def test_shelf_auto_rechecks_with_visible_hand_outside_route(self):
        self.recheck_lift([[5, 5, 9, 12]])

    def test_455ms_during_left_endpoint_trim_rechecks_before_first_send(self):
        self.recheck_lift([], delayed=True)

    def test_workstation_multisecond_image_loss_rejoins_observer_without_hand_stop(self):
        self.recheck_lift([], delayed=True, workstation=True)

    @patch("active.session.report")
    def recheck_lift(self, outside, report, *, delayed=False, workstation=False):
        from active.lift import Lift
        from active.session import Active
        from active.vision import Cameras

        p, g = self.player, self.guard
        node = p.node
        task = p.active = Active(node, p.command, [])
        task.player, task.transit, task.lift_guard = p, True, Lift(p.command)
        g.stop_only = g.auto_resume = True
        if workstation:
            node.isaac_motion_state = Mock()
            g.grasp_test = task.grasp_test = True
            g.read_pair = lambda: json.loads(self.path.read_bytes())
            g.hand_status = Mock()
        task.stage("left_observe")
        task.request = Mock()
        task.vision = Mock(enabled=True)
        task.vision.blocked.return_value = False
        task.vision.fresh_pair.return_value = (100, 101)
        if workstation:
            task.vision.ros_only = True
            task.vision.hand_guard = g
            task.vision.fresh_pair = lambda **kwargs: Cameras.fresh_pair(task.vision, **kwargs)
        sweep = task.vision.prepare_sweep.return_value.result.return_value
        sweep.wrist_intersection.return_value = "unknown wrist"
        sweep.hand_intersection.return_value = None
        node.limits = [(-3., 3.)] * 15
        p.next_check = float("inf")
        clock = SimpleNamespace(nanoseconds=10_000_000_000)
        node.get_clock = lambda: SimpleNamespace(now=lambda: clock)
        # Slight right-side encoder offset must not enter the new profile.
        measured = (.002,) + (0.,) * 6 + (.003,) + (0.,) * 7
        node.state = lambda: (clock.nanoseconds, measured, (0.,) * 15)
        # The two consecutive pairs and the failed poll from the 18:17 run.
        poll = 1796725171632704466
        if delayed:
            clock.nanoseconds = 1796725171177193604 + 183695964
        def frame(wrist=False):
            t = clock.nanoseconds
            if delayed and t <= poll + (2_000_000_000 if workstation else 0):
                self.put(stamps=[1796725171177193604, 1796725171212216064],
                         sam_stamp=1796725168826433105)
                return
            if delayed and t <= poll + 20_000_000:
                self.put(stamps=[1796725171378684814, 1796725171413657471],
                         sam_stamp=1796725168826433105, gaps=1)
                return
            self.put(stamps=[t - 10_000_000, t], sam_stamp=0 if workstation else t - 100_000_000, gaps=int(delayed),
                     hands=outside if g.paused or p.scene_resumes else [],
                     wrist=[[t, [t, [0.] * 16], [[4, 148, 26, 19]]]] if wrist else [])
        def pump(dt):
            clock.nanoseconds += round(dt * 1e9)
            frame()
        node.pump = pump
        left = p.arm["left"]
        publish = left.publish
        def inject(msg):
            left.publish = publish
            if delayed:
                clock.nanoseconds = poll
            else:
                frame(wrist=True)
            publish(msg)
        left.publish = inject
        frame()
        from trajectory_profile import Profile
        with patch("active.hand_stop.time.time_ns", side_effect=lambda: clock.nanoseconds), \
                patch("motion.Profile", wraps=Profile) as profiles:
            if delayed:
                p.trim[0] = .002
                p.follow([(.012,) + (0.,) * 14], .014, correcting=True)
            else:
                p.follow([(.008,) + (0.,) * 14, (.014,) + (0.,) * 14])
        self.assertEqual(p.scene_resumes, 1)
        self.assertEqual(g.present, bool(outside))
        checks = [c.kwargs for c in report.call_args_list if c.args[0] == "hand_route_recheck"]
        self.assertEqual([c["hand_outside_route"] for c in checks], [bool(outside)])
        self.assertEqual(task.request.call_count, 2)
        self.assertEqual([c.args[0] for c in task.request.call_args_list], ["validate"] * 2)
        points = task.request.call_args.kwargs["points"]
        self.assertAlmostEqual(points[0][0], .002)
        self.assertAlmostEqual(points[-1][0], .014)
        self.assertTrue(all(not any(q[7:]) for q in points))
        self.assertTrue(left.publisher.publish.called)
        first = left.publisher.publish.call_args_list[0].args[0].header.stamp
        self.assertGreaterEqual(first.sec * 10**9 + first.nanosec,
                                (poll if delayed else 10_000_000_000) + 100_000_000
                                + (2_000_000_000 if workstation else 0))
        self.assertLess(checks[0]["clear_seconds"], 1.)
        self.assertGreaterEqual(checks[0]["pairs"], 6)
        if workstation:
            self.assertEqual(checks[0]["masks"], 0)
        else:
            self.assertGreaterEqual(checks[0]["masks"], 2)
        if not delayed:
            self.assertEqual([c.kwargs["rate"] for c in profiles.call_args_list], [4., 4.])
        if delayed:
            self.assertEqual(g.gaps, 1)
            self.assertEqual(sum(c.args[0] == "hand_image_gap_hold" for c in report.call_args_list), 1)
        p.arm["right"].publisher.publish.assert_not_called()
        p.finger.publisher.publish.assert_not_called()
        self.assertFalse(g.paused or g.failed)
        if workstation:
            g.hand_status.assert_not_called()
            transitions = [c.args[0] for c in node.isaac_motion_state.call_args_list]
            self.assertEqual(transitions[-3:], ["rgb_hold", "rechecking", "issued"])

    def test_workstation_stale_pair_cannot_assert_or_clear_a_hand_threat(self):
        from active.hand_stop import LiftHold

        g = self.guard
        g.read_pair = lambda: json.loads(self.path.read_bytes())
        g.grasp_test = g.auto_resume = g.stop_only = g.in_transit = g.polling_transit = True
        g.hand_status, g.route, g.pose = Mock(), Mock(), (0.,) * 15
        g.route.hand_intersection.return_value = ("planned", "openarm_right_hand")
        now = self.row["stamps"][1]
        with patch("active.hand_stop.time.time_ns", return_value=now):
            self.put(stamps=[now - 3_000_000_000] * 2, hands=[[2, 2, 12, 12]])
            with self.assertRaises(LiftHold):
                self.player.finger.publish("gap")
            g.hand_status.assert_not_called()
            self.put(hands=[[2, 2, 12, 12]])
            with self.assertRaises(LiftHold):
                self.player.finger.publish("threat")
            g.hand_status.assert_called_once_with(True)
        with patch("active.hand_stop.time.time_ns", return_value=now + 4_000_000_000):
            self.put()
            with self.assertRaises(LiftHold):
                self.player.finger.publish("gap during threat")
        g.hand_status.assert_called_once_with(True)
        self.player.finger.publisher.publish.assert_not_called()

    def test_workstation_two_hand_holds_rebuild_right_approach_from_rest(self):
        from active.session import Active
        from test_active_sweep import SweptVolume

        p, g = self.player, self.guard
        node = p.node
        task = p.active = Active(node, p.command, [])
        task.player, task.anchor = p, tuple(p.command)
        g.grasp_test = task.grasp_test = g.auto_resume = g.stop_only = True
        task.stage("right_approach")
        task.transit = g.polling_transit = True
        scene = SweptVolume()
        scene.setUp()
        task.sweep = g.route = scene.still
        task.vision = Mock(enabled=True)
        task.vision.blocked.return_value = False
        task.vision.prepare_sweep.return_value.result.return_value = scene.still
        def plan(op, **data):
            if op == "approach":
                return {"path": [list(p.command[7:14]), *data["path"]], "strategy": "REBUILD"}
            self.assertEqual(op, "validate")
        task.request = Mock(side_effect=plan)
        clock = SimpleNamespace(nanoseconds=10_000_000_000)
        node.get_clock = lambda: SimpleNamespace(now=lambda: clock)
        node.limits = [(-3., 3.)] * 15
        p.next_check, p.finger_command = float("inf"), 0.
        outside, inside = [[5, 5, 9, 12]], [[155, 85, 10, 10]]
        row = dict(self.row, stamps=[clock.nanoseconds] * 2, hands=outside)
        g.read_pair = lambda: row
        g.pose = p.command
        changes, sends, clear_pairs, reissued = [], [], [], []
        g.hand_status = changes.append
        held_at, speed, offset = 0, 0., 0.
        node.state = lambda: (clock.nanoseconds, (offset / 2,) + (0.,) * 6 + (offset,) + (0.,) * 7,
                              (0.,) * 7 + (speed,) + (0.,) * 7)

        def pump(dt):
            nonlocal offset, speed
            clock.nanoseconds += round(dt * 1e9)
            age = (clock.nanoseconds - held_at) / 1e9
            if g.paused:
                if p.scene_resumes == 1 and .10 <= age < .14:
                    speed, offset = .06, .006
                elif p.scene_resumes == 1 and age >= .14:
                    speed, offset = 0., .014 if age >= .23 else .006
                if age > .30 and row["hands"] == inside:
                    if p.scene_resumes == 1:
                        clock.nanoseconds += 35_000_000_000
                    row["hands"] = outside if p.scene_resumes == 0 else []
                    clear_pairs.append(clock.nanoseconds)
                self.assertLess(age, 40.)
            row["stamps"] = [clock.nanoseconds - 2_000_000, clock.nanoseconds]
        node.pump = pump

        right = p.arm["right"]
        guarded_publish = right.publish
        def publish(msg):
            nonlocal held_at
            if not g.hand_stopped and len(sends) in (1, 3):
                clock.nanoseconds += 3_000_000
                held_at = clock.nanoseconds
                row.update(stamps=[held_at - 2_000_000, held_at], hands=inside)
            guarded_publish(msg)
        def accepted(msg):
            self.assertFalse(g.paused)
            self.assertNotEqual(row["hands"], inside)
            sends.append(msg)
            if g.hand_stopped:
                reissued.append((p.scene_resumes, p.command[7]))
        right.publish, right.publisher.publish.side_effect = publish, accepted
        def report(event, **details):
            if event == "hand_route_recheck":
                self.assertEqual(clock.nanoseconds, clear_pairs[-1])
                self.assertEqual(details["pairs"], 1)
                self.assertEqual(details["hand_outside_route"], details["epoch"] == 1)
        with patch("time.time_ns", side_effect=lambda: clock.nanoseconds), \
             patch("time.monotonic", side_effect=lambda: clock.nanoseconds / 1e9), \
             patch("active.session.report", side_effect=report):
            p.follow_grasp_waypoints([(0.,) * 7 + (.16,) + (0.,) * 7], "right")
        self.assertEqual(changes, [True, False, True, False])
        self.assertEqual(len(clear_pairs), 2)
        self.assertEqual(reissued, [(1, 0.), (2, .014)])
        self.assertEqual([c.args[0] for c in task.request.call_args_list],
                         ["validate", "approach", "validate", "approach", "validate"])
        for q in task.request.call_args.kwargs["points"]:
            self.assertAlmostEqual(q[0], .007)
            self.assertEqual(q[1:7], [0.] * 6)
        self.assertFalse(g.paused or g.failed)
        p.arm["left"].publisher.publish.assert_not_called()
        p.finger.publisher.publish.assert_not_called()

    def test_workstation_observer_motion_reprojects_visible_hand(self):
        g = self.guard
        g.grasp_test = g.stop_only = g.auto_resume = g.observer_still = True
        g.read_pair = lambda: self.row
        g.pose, g.route = (0.,) * 15, Mock(held_observer=True)
        import numpy as np
        g.route.joints = np.zeros((1, 14))
        g.route.hand_intersection.return_value = ("observer", "openarm_left_hand")
        g.assess([[2, 3, 5, 6]])
        self.assertTrue(g.visible_clear(g.route))
        g.observer_still = False
        g.assess([[2, 3, 5, 6]])
        self.assertTrue(g.paused and g.conflict)
        self.assertIsNone(g.stationary_left)
        g.route.hand_intersection.return_value = None
        g.assess([[10, 10, 5, 6]])
        self.assertTrue(g.paused and g.visible_clear(g.route))

    def test_workstation_observes_hand_before_first_sweep_without_sending(self):
        g = self.guard
        g.grasp_test = True
        g.read_pair = lambda: dict(self.row, hands=[[1, 2, 5, 5]])
        g.check()
        self.assertTrue(g.present)
        self.assertFalse(g.failed or g.paused)
        with self.assertRaisesRegex(HandStop, "No checked workstation sweep"):
            self.player.arm["right"].publish("unplanned")
        self.player.arm["right"].publisher.publish.assert_not_called()

    def test_workstation_gap_at_rest_before_right_pickup(self):
        from active.hand_pause import wait_clear
        from active.hand_stop import LiftHold
        from active.vision import Cameras

        g, p = self.guard, self.player
        clock = self.row["stamps"][1]
        g.read_pair = lambda: json.loads(self.path.read_bytes())
        g.grasp_test = g.auto_resume = g.stop_only = True
        g.route, g.hand_status, g.pose = Mock(), Mock(), p.command
        self.put(stamps=[clock - 2_000_000_000] * 2)
        camera = Mock(ros_only=True, hand_guard=g, enabled=True)
        camera.blocked.return_value = False
        camera.fresh_pair = lambda **kwargs: Cameras.fresh_pair(camera, **kwargs)
        task = SimpleNamespace(node=p.node, vision=camera, phase="left_aim", sweep=None, transit=False)
        def pump(dt):
            nonlocal clock
            clock += int(dt * 1e9)
            self.put(stamps=[clock - 5_000_000, clock])
        def feedback(**kwargs):
            g.check()
            return p.command, (0.,) * 15
        p.node.pump, p.feedback = pump, feedback
        with patch("active.hand_stop.time.time_ns", side_effect=lambda: clock):
            g.check()
            self.assertTrue(g.paused and g.stale)
            with self.assertRaises(LiftHold):
                p.finger.publish("withheld between arm and gripper commands")
            p.finger.publisher.publish.assert_not_called()
            wait_clear(task, p, g, Mock())
            self.assertFalse(g.paused or g.stale or g.failed)
            self.assertEqual(p.scene_resumes, 1)
            p.arm["right"].publisher.publish.assert_not_called()
            p.arm["right"].publish("next checked pickup command")
        g.hand_status.assert_not_called()

    def test_workstation_camera_gap_during_hand_hold_requires_recovered_pairs(self):
        from active.hand_pause import wait_clear
        from active.hand_stop import LiftHold

        p, g = self.player, self.guard
        g.grasp_test = g.stop_only = g.auto_resume = g.polling_transit = True
        g.route, g.pose, g.hand_status = Mock(), tuple(p.command), Mock()
        g.route.hand_intersection.return_value = ("planned", "openarm_right_hand")
        clock = self.row["stamps"][1]
        row = dict(self.row, hands=[[10, 10, 15, 15]])
        g.read_pair = lambda: row
        task = SimpleNamespace(node=p.node, phase="right_approach", transit=True,
                               sweep=g.route, vision=Mock(enabled=True))
        task.vision.blocked.return_value = False
        fresh = 0
        def pump(dt):
            nonlocal clock, fresh
            if not g.gap_hold:
                clock += 600_000_000
            else:
                clock += round(dt * 1e9)
                row.update(stamps=[clock - 2_000_000, clock], hands=[])
                fresh += 1
                self.assertLess(fresh, 12)
            p.last_stamp = clock
        def feedback(**kwargs):
            g.check()
            return p.command, (0.,) * 15
        p.node.pump, p.feedback = pump, feedback
        emitted = Mock()
        with patch("time.time_ns", side_effect=lambda: clock):
            with self.assertRaises(LiftHold):
                p.finger.publish("blocked")
            wait_clear(task, p, g, emitted)
            g.hand_status.assert_called_once_with(True)
            p.finger.publisher.publish.assert_not_called()
            p.finger.publish("reissued")
        self.assertEqual(emitted.call_args.kwargs["pairs"], 6)
        self.assertGreaterEqual(fresh, 6)
        self.assertFalse(g.hand_stopped)

    @patch("active.session.report")
    def test_carry_trim_rechecks_forecast_before_reissuing(self, report):
        from active.session import Active
        from grip import Grip

        p, g = self.player, self.guard
        node = p.node
        task = p.active = Active(node, p.command, [])
        task.player, task.loaded, task.transit, task.injected = p, True, True, True
        task.request = Mock()
        task.vision = Mock(enabled=True, carrying=True)
        task.vision.blocked.return_value = False
        task.vision.fresh_pair.return_value = True
        sweep = task.vision.prepare_sweep.return_value.result.return_value
        sweep.hand_intersection.return_value = ("planned", "openarm_right_left_finger", (148,102,151,78))
        g.stop_only = g.auto_resume = True
        task.stage("carry_to_shelf")
        p.grip = Grip([0.], closing_from=.024)
        p.grip.width, p.grip.load_target = .009, .50
        p.pickup_hold = p.grip.pickup_command = p.grip.hold = .00474
        p.command = (0.,) * 14 + (p.grip.hold,)
        p.finger_command = p.grip.hold
        node.limits = [(-3., 3.)] * 15
        p.next_check = float("inf")
        clock = SimpleNamespace(nanoseconds=10_000_000_000)
        node.get_clock = lambda: SimpleNamespace(now=lambda: clock)
        measured = (0.,) * 7 + (.002,) + (0.,) * 6 + (.009,)
        node.state = lambda: (clock.nanoseconds, measured, (0.,) * 15)
        def pump(dt):
            clock.nanoseconds += round(dt*1e9)
            t = clock.nanoseconds
            node.finger_sample = (t*1e-9, .009, .51)
            self.put(stamps=[t-10_000_000, t], sam_stamp=t-90_000_000,
                     hands=[[148,102,151,78]] if 10_010_000_000 <= t < 10_300_000_000 else [])
            if g.paused:
                self.assertEqual([pub.publish.call_count for pub in self.raw], [1,1,0])
        node.pump = pump
        pump(0)
        with patch("time.time_ns", side_effect=lambda: clock.nanoseconds):
            p.follow([(0.,)*7 + (.012,) + (0.,)*6 + (.00474,)], .014, correcting=True)
        self.assertEqual(p.scene_resumes, 1)
        self.assertEqual([c.args[0] for c in task.request.call_args_list], ["validate", "validate"])
        points = task.request.call_args.kwargs["points"]
        self.assertAlmostEqual(points[0][7], .002)
        self.assertAlmostEqual(points[-1][7], .012)
        self.assertFalse(g.paused or g.failed)
        p.finger.publisher.publish.assert_not_called()
        self.assertLess(clock.nanoseconds, 15_000_000_000)

    def test_stationary_lift_holds_until_five_seconds_after_last_hand(self):
        self.lift_end()

    def test_lift_hand_predating_standstill_latches(self):
        with self.assertRaisesRegex(HandStop, "Hand enters route"):
            self.lift_end("old")

    def test_first_overlap_on_loaded_gripper_latches(self):
        with self.assertRaisesRegex(HandStop, "Hand enters route"):
            self.lift_end("gripper")

    def test_moving_lift_never_arms_recovery(self):
        with self.assertRaisesRegex(HandStop, "Hand enters route"):
            self.lift_end("moving")

    def test_frozen_lift_rejects_drift(self):
        with self.assertRaisesRegex(HandStop, "pose or grip changed"):
            self.lift_end("drift")

    def test_frozen_lift_rejects_grip_loss(self):
        with self.assertRaisesRegex(HandStop, "pose or grip changed"):
            self.lift_end("load")

    def test_frozen_lift_times_out_without_clearance(self):
        with self.assertRaisesRegex(HandStop, "within 30"):
            self.lift_end("timeout")

    def lift_end(self, fault=None):
        events = patch("active.session.report")
        report = events.start()
        self.addCleanup(events.stop)
        from active.session import Active
        from grip import Grip

        p, g = self.player, self.guard
        t0 = 1796726587976847000
        node = p.node
        node.limits = [(-3., 3.)] * 15
        node.pump = lambda dt: tick(round(dt * 1e9))
        p.next_check = float("inf")
        p.grip = Grip([0.], closing_from=.024)
        p.grip.width, p.grip.load_target = .010074, .51
        p.pickup_hold = p.grip.pickup_command = p.grip.hold = .005928
        p.command = (0.,) * 14 + (p.grip.hold,)
        task = p.active = Active(node, p.command, [])
        task.anchor, task.player, task.auto_shelf = p.command, p, {}
        task.vision = Mock(enabled=True, carrying=True)
        task.vision.blocked.return_value = False
        task.vision.fresh_pair.return_value = True
        g.stop_only = g.auto_resume = True
        route = Mock()
        route.wrist_intersection.return_value = "unknown wrist"
        route.hand_intersection.side_effect = lambda boxes, q: (
            "measured", "openarm_right_link5" if boxes[0][0] == 216 and fault != "gripper" else "openarm_right_hand", boxes[0])
        p.follow = Mock(side_effect=lambda pts: setattr(g, "route", route))
        clock = t0
        def tick(step):
            nonlocal clock
            clock += step
            elapsed = (clock - t0) * 1e-9
            hit = .5 <= elapsed < .65
            again = .65 <= elapsed < 1 or 5.6 <= elapsed < 6 or fault == "timeout" and elapsed >= 1
            hands = [[216, 117, 90, 22]] if hit else [[146, 115, 133, 40]] if again else []
            wrist = [[clock, [clock, [0.] * 16], [[4, 148, 26, 19]]]] if again else []
            self.put(stamps=[clock - 150_000_000, clock - 170_000_000], hands=hands, wrist=wrist,
                     first_hand_ns=t0 if fault == "old" and hit else clock - 170_000_000,
                     sam_stamp=clock - 250_000_000)
            node.finger_sample = (clock * 1e-9, .010074, .41 if fault == "load" and again else .51)
            q = (.006 if fault == "drift" and again else 0.,) + (0.,) * 13 + (.010074,)
            v = (.051 if fault == "moving" else 0.,) + (0.,) * 14
            node.state = lambda: (clock, q, v)
        tick(0)
        try:
            with patch("time.time_ns", side_effect=lambda: clock), patch("time.monotonic", side_effect=lambda: (clock-t0)*1e-9):
                task.move("lift", "right", [(0.,) * 7], dwell=.6)
        finally:
            self.assertIsNone(g.lift_endpoint)
            for pub in self.raw:
                pub.publish.assert_not_called()
            p.follow.assert_called_once()
            if fault:
                self.assertEqual(p.scene_resumes, 0)
        self.assertGreaterEqual(clock - t0, 11_600_000_000)
        self.assertIs(g.route, route)
        self.assertEqual(p.command[-1], .005928)
        self.assertEqual(p.scene_resumes, 1)
        self.assertEqual([c.args[0] for c in report.call_args_list],
                         ["stage", "hand_route_hold", "hand_route_recheck", "reached"])

    def test_auto_observer_keeps_measured_contact_latched(self):
        g = self.guard
        g.stop_only = g.auto_resume = g.observing = g.polling_transit = True
        g.route, g.pose = Mock(), (0.,) * 15
        g.route.hand_intersection.return_value = None
        self.put(hands=[[10, 15, 8, 12]])
        g.check()
        self.assertFalse(g.paused)
        g.route.hand_intersection.return_value = ("measured", "openarm_left_hand")
        self.put(hands=[[10, 15, 9, 12]])
        with self.assertRaisesRegex(HandStop, "measured"):
            g.check()
        self.put()
        with self.assertRaises(HandStop):
            g.check()

    def test_464ms_gap_never_publishes_and_requires_new_clearance(self):
        g = self.guard
        g.stop_only = g.auto_resume = g.in_transit = True
        now = self.row["stamps"][1]
        self.put(stamps=[now - 464200000, now - 426800000])
        with patch("active.hand_stop.time.time_ns", return_value=now):
            g.check()
            self.assertTrue(g.stale and g.paused and g.gap_hold)
            with self.assertRaises(HandStop):
                self.player.finger.publish("stale")
            self.put(gaps=1)
            g.check()
            self.assertFalse(g.stale)
            self.assertTrue(g.paused and g.gap_hold)
            with self.assertRaises(HandStop):
                self.player.finger.publish("still waiting")
            self.player.finger.publisher.publish.assert_not_called()
            g.in_transit = False
            self.put(gaps=2)
            with self.assertRaisesRegex(HandStop, "outside transit"):
                g.check()

    def test_expiry_while_projecting_vetoes_send_and_hard_timeout_still_latches(self):
        g = self.guard
        g.auto_resume = g.stop_only = g.observing = g.in_transit = True
        self.put()
        base = min(self.row["stamps"])
        with patch("active.hand_stop.time.time_ns",
                   side_effect=[base + 449_999_999, base + 450_000_001]):
            with self.assertRaisesRegex(HandStop, "Publication during hand hold"):
                self.player.arm["left"].publish("expired")
        self.assertTrue(g.stale and g.paused and not g.failed)
        self.player.arm["left"].publisher.publish.assert_not_called()
        with patch("active.hand_stop.time.time_ns", return_value=base + 1_000_000_001):
            with self.assertRaisesRegex(HandStop, "Invalid current RGB"):
                g.check()
        self.put()
        with self.assertRaises(HandStop):
            g.check()

    def test_relay_keeps_raw_and_predicted_shapes_paired_across_sam_and_fast_frames(self):
        from test_active_sweep import SweptVolume, at
        from hand_tracks import Tracks
        import numpy as np
        f = SweptVolume()
        f.setUp()
        g = self.guard
        g.stop_only = g.auto_resume = g.polling_transit = True
        g.route, g.pose = f.still, tuple(at(0))
        clock = [10**12]
        tracker = Tracks()
        def packets():
            for _ in range(5):
                clock[0] += 100_000_000
                yield json.dumps(dict(self.row, stamps=clock*2, sam_stamp=clock[0]))
            points = np.linspace([145., 170.], [240., 75.], 21)
            points[10, 1] += 3.
            for dx in (0, -5):
                clock[0] += 100_000_000
                pts = (points + [dx,0]) * 2
                track, = tracker.update(clock[0], [np.r_[pts.min(0), pts.max(0)]], horizon=1.15)
                shape = (np.vstack((pts,track["delta"])) / 2).tolist()
                yield json.dumps(dict(self.row, stamps=clock*2, hands=[track["rect"]], hand_shapes=[shape]))
                g.check()
                self.assertEqual(g.paused, dx != 0)
            yield json.dumps(dict(self.row, stamps=clock*2, hands=[[2,2,5,5]], semantic_only=True))
            g.check()
            self.assertEqual(len(g.shapes), 3)
            self.assertIsNone(g.shapes[-1])
            self.assertTrue(g.paused and g.conflict)
            clock[0] += 100_000_000
            yield json.dumps(dict(self.row, stamps=clock*2, hands=[[148, 80, 24, 20]]))
            with self.assertRaisesRegex(HandStop, "measured"):
                g.check()
        with patch("time.time_ns", side_effect=lambda: clock[0]):
            relay(self.run, packets(), auto=True)

    def test_late_auto_relay_packet_is_hold_only_and_preserves_exposure(self):
        t = [10**12]
        g = self.guard
        g.stop_only = g.auto_resume = g.in_transit = True
        def packets():
            for _ in range(5):
                t[0] += 100_000_000
                yield json.dumps(dict(self.row, stamps=t*2, sam_stamp=t[0]))
            stamp = t[0] + 100_000_000
            t[0] = stamp + 455_500_000
            yield json.dumps(dict(self.row, stamps=[stamp]*2, sam_stamp=stamp))
            g.check()
            self.assertEqual(g.last, [stamp, stamp])
            self.assertTrue(g.stale and g.paused and g.gap_hold)
            with self.assertRaises(HandStop):
                self.player.finger.publish("late")
            self.player.finger.publisher.publish.assert_not_called()
            t[0] += 50_000_000
            yield json.dumps(dict(self.row, stamps=t*2, sam_stamp=t[0]))
            g.check()
            self.assertTrue(g.paused and not g.stale)
            self.assertEqual(g.gaps, 2)
        with patch("active.hand_stop.time.time_ns", side_effect=lambda: t[0]):
            relay(self.run, packets(), auto=True)

    def test_relay_reports_missed_deadline_even_between_controller_polls(self):
        t = [10**12]
        def packets():
            for i in range(5):
                t[0] += 10**7
                yield json.dumps(dict(self.row, stamps=t*2, sam_stamp=t[0]))
            t[0] += 507900000
            yield json.dumps(dict(self.row, stamps=t*2, sam_stamp=t[0]))
            self.assertEqual(json.loads(self.path.read_text())["gaps"], 1)
            t[0] += 1100000000
            yield json.dumps(dict(self.row, stamps=t*2, sam_stamp=t[0]))
        with patch("active.hand_stop.time.time_ns", side_effect=lambda:t[0]), self.assertRaisesRegex(HandStop, "gap after readiness"):
            relay(self.run, packets(), auto=True)

    def test_only_persistent_stereo_conflict_permits_detour(self):
        import numpy as np
        from active.sweep import RouteSweep
        from test_active_sweep import SweptVolume, at, pose
        f = SweptVolume()
        f.setUp()
        f.project.wrist_rgb = {**f.chest, "hand_from_wrist": pose(.42, -1.)}
        direct = RouteSweep(f.project, f.chest, [at(0), at(.02), at(.55)], False)
        direct.times = np.array([0., .5, 3.])
        f.still.times = np.array([0.])
        g = self.guard
        g.route, g.pose = direct, tuple(at(0))
        g.polling_transit = g.require_3d = g.observer_still = True
        box = [[281, 85, 10, 10]]
        hand = dict(box=[[.53, -.02, .98], [.57, .02, 1.02]], support=21,
                    velocity=[0., 0., 0.])
        with patch("active.hand_stop.time.time_ns") as clock:
            def sample(ms, unresolved=False):
                t = 10**12 + ms * 10**6
                clock.return_value = t + 10**7
                packet = dict(source="stereo_landmarks", processed=True, stamps=[t, t],
                              hands=[hand], unresolved=[False, unresolved])
                self.put(stamps=[t, t], hand3d=packet, hands=box,
                         wrist=[[t, [t, [0.] * 16], box]])
                g.check()
            for ms in [0, 0, 0, 200, 400]:
                sample(ms)
                self.assertTrue(g.paused)
                self.assertFalse(g.detour_ready())
            sample(500)
            self.assertTrue(g.detour_ready())
            self.assertTrue(direct.stationary_intersection(g.stable_hand))
            self.assertTrue(g.blocks_candidate(direct, at(0)))
            self.assertFalse(g.blocks_candidate(f.still, at(0)))
            clock.return_value += 500_000_000
            self.assertTrue(g.blocks_candidate(f.still, at(0)))
            sample(1100, unresolved=True)
            self.assertFalse(g.detour_ready())
            for speed in (None, [.3, 0., 0.]):
                hand["velocity"] = speed
                sample(1200 if speed is None else 1400)
                self.assertFalse(g.detour_ready())

    def test_fixed_route_requires_bound_policy_and_latches_on_either_camera(self):
        t = self.row["stamps"][1]
        box = [[10, 10, 12, 25]]
        for event in (dict(hands=box), dict(wrist=[[t, [t, [0.] * 16], box]])):
            guard = Guard(self.run, any_hand=True)
            self.put(any_hand=True)
            guard.check()
            with self.assertRaisesRegex(HandStop, "policy mismatch"):
                Guard(self.run).check()
            self.put(any_hand=True, **event)
            for pub in (*self.player.arm.values(), self.player.finger):
                pub.guard = guard
                with self.assertRaisesRegex(HandStop, "fixed route"):
                    pub.publish("blocked")
                self.put(any_hand=True)
                pub.publisher.publish.assert_not_called()
        self.put()
        with self.assertRaisesRegex(HandStop, "policy mismatch"):
            Guard(self.run, any_hand=True).check()

    def test_fixed_relay_cannot_drop_a_hand_between_polls(self):
        t = self.row["stamps"][0]
        for semantic in (True, False):
            def packets():
                for i in range(5):
                    yield json.dumps({**self.row, "stamps": [t+i, t+i], "sam_stamp": t})
                Guard(self.run, any_hand=True).check()
                yield json.dumps({**self.row, "hands": [[1, 2, 3, 4]], "semantic_only": semantic})
                self.fail("hand latch must end the relay")

            with self.assertRaisesRegex(HandStop, "fixed route"):
                relay(self.run, packets(), any_hand=True)
            with self.assertRaisesRegex(HandStop, "fixed route"):
                Guard(self.run, any_hand=True).check()

    def test_wrist_region_uses_exposure_pose_and_blocks_publication(self):
        t = self.row["stamps"][1]
        self.guard.route = Mock()
        self.guard.pose = (0.0,) * 15
        arm = self.player.arm["right"]
        view = self.guard.route.wrist_intersection
        view.side_effect = [None, "planned"]
        sample = [0.0] * 16
        for x in (10, 145):
            region = [[x, 70, 18, 25]]
            self.put(wrist=[[t, [t, sample], region]])
            if x == 10:
                arm.publish("outside")
            else:
                with self.assertRaisesRegex(HandStop, "Wrist hand"):
                    arm.publish("inside")
            view.assert_called_with(region, self.guard.pose, sample)
        self.put()
        with self.assertRaises(HandStop):
            arm.publish("clear after latch")
        arm.publisher.publish.assert_called_once_with("outside")

    def test_wrist_forecast_passes_through_only_with_matching_geometry(self):
        t = self.row["stamps"][1]
        self.guard.route = Mock()
        self.guard.pose = (0.,) * 15
        self.guard.stop_only = self.guard.auto_resume = True
        self.guard.route.wrist_intersection.return_value = None
        box, sample = [[50, 85, 115, 10]], [0.] * 16
        shapes = [[[50, 85], [60, 95]] * 10 + [[55, 90], [105, 0]]]
        self.put(wrist=[[t, [t, sample], box, shapes]])
        self.guard.check()
        self.guard.route.wrist_intersection.assert_called_once_with(
            box, self.guard.pose, sample, shapes)
        self.put(wrist=[[t, [t, sample], box, []]])
        with self.assertRaises(HandStop):
            self.guard.check()

    def test_wrist_requires_exposure_matched_feedback(self):
        t = self.row["stamps"][1]
        self.put(wrist=[[t, [t - 26_000_000, [0.0] * 16], [[1, 2, 3, 4]]]])
        with self.assertRaisesRegex(HandStop, "Invalid wrist pose"):
            self.guard.check()

    def test_each_view_stops_both_arms_and_gripper_even_after_green(self):
        for source in (
            "SAM3 wrist",
            "MediaPipe chest",
            "SAM3 chest",
            "MediaPipe wrist",
        ):
            self.guard = Guard(self.run)
            self.player.lease.hand_guard = self.guard
            for pub in (*self.player.arm.values(), self.player.finger):
                pub.guard = self.guard
            self.put()
            self.player.lease.check()
            for pub in (*self.player.arm.values(), self.player.finger):
                pub.publish("before")
            self.put(veto=source)
            with self.assertRaisesRegex(HandStop, source):
                self.player.arm["right"].publish("after")
            self.put()
            self.player.lease.lamp = b"GREEN"
            with self.assertRaises(HandStop):
                self.player.lease.check()
            for pub in (*self.player.arm.values(), self.player.finger):
                with self.assertRaises(HandStop):
                    pub.publish("after")
            for raw in self.raw:
                raw.publish.assert_called_once_with("before")
                raw.reset_mock()

    def test_missing_start_cannot_publish_first_command(self):
        for pub in (*self.player.arm.values(), self.player.finger):
            with self.assertRaises(HandStop):
                pub.publish("unsafe")
        for raw in self.raw:
            raw.publish.assert_not_called()

    def test_duplicate_input_and_source_closure_latch_at_relay(self):
        line = json.dumps(self.row)
        with self.assertRaisesRegex(HandStop, "Repeated"):
            relay(self.run, [line, line])
        with self.assertRaises(HandStop):
            self.guard.check()
        relay(self.run, [line])
        with self.assertRaisesRegex(HandStop, "closed"):
            Guard(self.run).check()

    def test_no_credit_for_skew_old_future_incomplete_or_cross_trial(self):
        t = self.row["stamps"][1]
        for updates in (
            {"run": "other"},
            {"serials": SERIALS[::-1]},
            {"veto": None},
            {"veto": 0},
            {"stamps": [t]},
            {"stamps": [t - 45_000_001, t]},
            {"stamps": [t + 1, t]},
            {"stamps": [t - 450_000_001] * 2},
        ):
            with self.assertRaises(HandStop):
                validate({**self.row, **updates}, self.run, t)

    def test_repeated_reads_expire_and_never_renew_operator(self):
        self.put()
        previous = self.player.lease.last
        self.player.lease.check()
        self.assertEqual(previous, self.player.lease.last)
        with (
            patch(
                "active.hand_stop.time.time_ns",
                return_value=self.row["stamps"][1] + 450_000_001,
            ),
            self.assertRaises(HandStop),
        ):
            self.player.lease.check()

    def test_gap_at_sixth_pair_restarts_only_before_ready(self):
        # Five initial pairs, then a fresh pair arrives after the prior one
        # expired. A late SAM result for the old sequence cannot unlock it.
        base = self.row["stamps"][0]

        def frame(ms, sam=0):
            t = base + ms * 1_000_000
            clock.return_value = t + 150_000_000
            return json.dumps(
                {**self.row, "stamps": [t, t + 35_000_000], "sam_stamp": sam}
            )

        def packets():
            for ms in range(0, 1000, 200):
                yield frame(ms)
                self.assertFalse(self.path.exists())
            for ms in range(1200, 2200, 200):
                yield frame(ms, base)
                self.assertFalse(self.path.exists())
            yield frame(2200, base + 1200_000_000)
            self.guard.check()
            self.assertEqual(self.guard.last[0], base + 2200_000_000)
            yield frame(2600, base + 1200_000_000)

        with (
            patch("active.hand_stop.time.time_ns") as clock,
            self.assertRaisesRegex(HandStop, "gap after readiness"),
        ):
            relay(self.run, packets())
        with self.assertRaisesRegex(HandStop, "gap after readiness"):
            self.guard.check()

    def test_veto_and_stale_current_pair_are_fatal_during_warmup(self):
        for veto, reason in (
            ("SAM3 wrist", "SAM3 wrist"),
            (False, "Invalid current RGB"),
        ):
            with self.assertRaisesRegex(HandStop, reason):
                relay(
                    self.run, [json.dumps({**self.row, "veto": veto, "stamps": [1, 2]})]
                )
            with self.assertRaisesRegex(HandStop, reason):
                Guard(self.run).check()

    def test_forecast_enters_swept_route_and_blocks_new_publish(self):
        from single.hand_tracks import Tracks
        from test_active_sweep import SweptVolume, at

        fixture = SweptVolume()
        fixture.setUp()
        self.guard.route = fixture.still
        self.guard.pose = tuple(at(0))
        trajectory = Tracks()

        def place(t, x):
            track = trajectory.update(t, [[x - 10, 170, x + 10, 190]], horizon=1.15)
            self.put(hands=[track[0]["rect"]])
            return track[0]["id"]

        ident = place(1_000_000_000, 500)
        self.player.arm["right"].publish("far")
        self.assertEqual(ident, place(1_100_000_000, 510))
        self.player.arm["right"].publish("away")
        self.assertEqual(ident, place(1_200_000_000, 480))
        with self.assertRaisesRegex(HandStop, "Hand enters route"):
            self.player.arm["right"].publish("approaching")
        self.put(hands=[])
        with self.assertRaises(HandStop):
            self.player.finger.publish("after")

    def test_hand_without_route_and_corrupt_projection_fail_closed(self):
        self.put(hands=[[10, 20, 30, 40]])
        with self.assertRaisesRegex(HandStop, "without a checked route"):
            self.guard.check()
        self.put(hands=[[0, 0, 400, 40]])
        with self.assertRaisesRegex(HandStop, "bounds"):
            Guard(self.run).check()

    def test_sam_adds_hand_without_refreshing_the_fast_pair(self):
        t = self.row["stamps"][1]

        def packets():
            for i in range(5):
                s = t + i * 1_000_000
                yield json.dumps({**self.row, "stamps": [s, s], "sam_stamp": t})
            yield json.dumps(
                {**self.row, "semantic_only": True, "hands": [[90, 80, 40, 20]]}
            )
            last = json.loads(self.path.read_text())
            self.assertEqual(last["stamps"], [t + 4_000_000] * 2)
            self.assertEqual(last["first_hand_ns"], min(self.row["stamps"]))
            self.assertEqual(last["hands"], [[90, 80, 40, 20]])

        with patch("active.hand_stop.time.time_ns", return_value=t + 50_000_000):
            relay(self.run, packets())


class TemporalGuardTests(unittest.TestCase):
    def test_expiry_and_unresolved_never_clear_with_new_fast_frame(self):
        now = time.time_ns()
        run = "/tmp/openarm-hand-rgb-12345678"
        with TemporaryDirectory() as temp:
            for lag, unresolved, shift in [(451000000, False, 0), (10000000, True, 0),
                                           (10000000, False, 1)]:
                guard = Guard(run)
                guard.path = Path(temp) / "state"
                guard.require_3d = True
                pair = [now - lag] * 2
                packet = dict(processed=True, stamps=pair, hands=[], unresolved=[unresolved, False])
                guard.path.write_text(json.dumps(dict(run=run, stamps=[now] * 2, serials=SERIALS,
                    veto=False, sam_stamp=pair[0] - shift, hand3d=packet)))
                with self.assertRaises(HandStop):
                    guard.check()
                self.assertTrue(guard.failed)

    def test_same_3d_packet_can_pause_future_but_not_override_current_contact(self):
        import numpy as np
        from test_active_sweep import SweptVolume, at
        fixture = SweptVolume()
        fixture.setUp()
        run = "/tmp/openarm-hand-rgb-12345678"
        with TemporaryDirectory() as temp:
            guard = Guard(run)
            guard.route, guard.pose = fixture.still, tuple(at(0))
            guard.route.times = np.array([0.0])
            guard.require_3d = guard.polling_transit = True
            guard.path = Path(temp) / "state"
            def sample(y, v):
                now = time.time_ns()
                pair = [now - 10000000] * 2
                hand = dict(box=[[-.02, y-.02, .98], [.02, y+.02, 1.02]], support=10,
                            velocity=[0., v, 0.])
                packet = dict(processed=True, stamps=pair, hands=[hand], unresolved=[False, False])
                guard.path.write_text(json.dumps(dict(run=run, stamps=[now]*2, serials=SERIALS,
                    veto=False, sam_stamp=pair[0], hand3d=packet)))
                guard.check()
            sample(.52, .8)
            self.assertFalse(guard.paused)
            sample(.52, -.8)
            self.assertTrue(guard.paused)
            with self.assertRaisesRegex(HandStop, "measured"):
                sample(0., 0.)

    def test_stereo_requires_current_pair_and_per_view_projections(self):
        run = "/tmp/openarm-hand-rgb-12345678"
        with TemporaryDirectory() as temp:
            for skew, missing, valid in [(0, False, True), (1, False, False), (0, True, False)]:
                guard = Guard(run)
                guard.path = Path(temp) / "state"
                guard.require_3d = True
                now = time.time_ns()
                pair = [now - 20_000_000, now - 10_000_000]
                packet = dict(source="stereo_landmarks", processed=True,
                              stamps=[pair[0] - skew, pair[1]], hands=[], unresolved=[False, missing])
                guard.path.write_text(json.dumps(dict(run=run, stamps=pair, serials=SERIALS,
                    veto=False, sam_stamp=now - 1_000_000_000, hand3d=packet)))
                if valid:
                    guard.check()
                else:
                    with self.assertRaises(HandStop):
                        guard.check()

    def test_fast_pair_can_pause_transit_with_slow_sam_and_clear_2d_projections(self):
        import numpy as np
        from test_active_sweep import SweptVolume, at

        fixture = SweptVolume()
        fixture.setUp()
        run = "/tmp/openarm-hand-rgb-12345678"
        guard = Guard(run)
        guard.route, guard.pose = fixture.still, tuple(at(0))
        guard.route.times = np.array([0.0])
        guard.require_3d = guard.polling_transit = True
        with TemporaryDirectory() as temp, patch.object(guard.route, "hand_intersection", return_value=None), \
                patch.object(guard.route, "wrist_intersection", return_value=None):
            guard.path = Path(temp) / "state"
            for velocity, paused in ((.8, False), (-.8, True)):
                now = time.time_ns()
                pair = [now - 10_000_000] * 2
                hand = dict(box=[[-.02, .50, .98], [.02, .54, 1.02]], support=21,
                            velocity=[0., velocity, 0.])
                packet = dict(source="stereo_landmarks", processed=True, stamps=pair,
                              hands=[hand], unresolved=[False, False])
                box = [[12, 14, 20, 30]]
                row = dict(run=run, stamps=pair, serials=SERIALS, veto=False,
                           sam_stamp=now - 1_361_000_000, hand3d=packet,
                           hands=box, wrist=[[pair[1], [pair[1], [0.] * 16], box]])
                guard.path.write_text(json.dumps(row))
                guard.check()
                self.assertEqual(guard.paused, paused)
