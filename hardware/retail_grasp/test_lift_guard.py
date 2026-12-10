"""Native observer publication boundary. No robot, ROS graph or CAN sockets."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from active.hand_stop import Guard, HandStop
from active.lift import Lift, LiftStop
from active.session import Active
from motion import Player
from trajectory_profile import Profile


class ObserverPublicationTests(unittest.TestCase):
    def setUp(self):
        self.q = (0.0,) * 14 + (0.012,)
        node = NS(mock=False, create_publisher=Mock(side_effect=lambda *args: Mock()))
        self.t = node.active_control = Active(node, self.q, [])
        self.t.anchor = self.q
        self.t.phase = "left_observe"
        self.t.vision = Mock(enabled=True, reason="obstructed")
        self.t.vision.blocked.return_value = False
        self.t.vision.fresh_pair.return_value = (100, 101)
        self.t.sweep = Mock()
        self.t.lift_guard = Lift(self.q)
        self.p = self.t.player = Player(node, self.q)
        self.p.lease = Mock()
        self.path = Profile(self.q, [(0.3,) + self.q[1:]], stop_at_knots=True)
        self.t.checkpoint(self.p, self.q, self.q)

    def send(self):
        self.p.send_window(self.path, 0.0, 1_000_000_000)

    def test_clear_then_blocked_between_feedback_and_publication(self):
        self.send()
        self.t.vision.blocked.return_value = True
        with self.assertRaisesRegex(LiftStop, "obstructed"):
            self.send()
        self.t.vision.blocked.return_value = False
        with self.assertRaisesRegex(LiftStop, "obstructed"):
            self.send()
        self.p.arm["left"].publish.assert_called_once()
        self.p.arm["right"].publish.assert_not_called()
        self.p.finger.publish.assert_not_called()
        last = self.p.arm["left"].publish.call_args.args[0].points[-1]
        self.assertFalse(any(last.velocities) or any(last.accelerations))

    def test_moving_right_or_gripper_rejected_before_left_publish(self):
        for i in [7, 13, 14]:
            self.t.lift_guard = Lift(self.q)
            q = list(self.q)
            q[i] += 0.002
            self.path = Profile(self.q, [q])
            with self.assertRaisesRegex(LiftStop, "right arm or gripper"):
                self.send()
        self.p.arm["left"].publish.assert_not_called()

    def test_temporal_obstacle_does_not_enter_resume(self):
        self.t.metric = Mock()
        self.t.metric.assess.return_value = "3D obstacle intersects wrist_camera"
        with self.assertRaisesRegex(LiftStop, "wrist_camera"):
            self.t.checkpoint(self.p, self.q, self.q)
        self.t.metric.wait.assert_not_called()
        self.t.metric.assess.return_value = None
        with self.assertRaises(LiftStop):
            self.send()

    def test_no_publish_with_bad_pair_or_missing_sweep(self):
        for stamps in (None, (1, 50_000_000)):
            self.t.lift_guard = Lift(self.q)
            self.t.lift_guard.actual = self.q
            self.t.vision.fresh_pair.return_value = stamps
            with self.assertRaisesRegex(LiftStop, "RGB pair"):
                self.send()
        self.t.sweep = None
        self.t.lift_guard = Lift(self.q)
        with self.assertRaisesRegex(LiftStop, "sweep"):
            self.send()
        self.p.arm["left"].publish.assert_not_called()

    def test_each_hand_view_vetoes_before_projection(self):
        g = Guard("/tmp/openarm-hand-rgb-12345678")
        g.route = Mock()
        g.pose = self.q
        g.observing = True
        for chest, wrist in (
            ([[1, 2, 3, 4]], []),
            ([], [[1, [1, self.q], [[1, 2, 3, 4]]]]),
        ):
            with self.assertRaisesRegex(HandStop, "left observation"):
                g.assess(chest, wrist)
        g.route.hand_intersection.assert_not_called()
        g.route.wrist_intersection.assert_not_called()

    @patch("active.session.report")
    def test_guard_spans_follow_and_settle_and_exits_on_success(self, _):
        self.t.lift_guard = None
        self.p.follow = Mock()
        self.p.settled = Mock()

        def check(*args, **kwargs):
            self.assertIsInstance(self.t.lift_guard, Lift)
            return self.q

        self.p.follow.side_effect = self.p.settled.side_effect = check
        for phase in ("left_observe", "left_aim"):
            self.t.move(phase, "left", [self.q[:7]])
            self.assertIsNone(self.t.lift_guard)

    @patch("active.session.report")
    def test_short_gap_during_observer_validation_or_dwell_never_sends(self, report):
        g = self.t.node.hand_guard = Guard("/tmp/openarm-hand-rgb-12345678")
        g.auto_resume = g.stop_only = True
        g.check = Mock()
        self.t.lift_guard = None
        self.p.feedback = Mock(return_value=(self.q, (0.,) * 15))
        self.t.node.pump = Mock()

        def hold(*args, **kwargs):
            self.assertTrue(g.in_transit and not g.polling_transit)
            g.paused = g.gap_hold = True
            g.route = self.t.sweep = Mock() if "dwell" in kwargs else None
            def clock():
                clock.now += 200_000_000
                g.last = [clock.now] * 2
                g.sam_stamp = clock.now - 100_000_000
                return clock.now
            clock.now = 0
            with patch("active.hand_pause.time.time_ns", side_effect=clock):
                self.t.checkpoint(self.p, self.q, (0.,) * 15)
            self.assertFalse(g.paused)
            self.assertIsNone(self.t.sweep)
            return self.q

        self.p.follow = self.p.settled = Mock(side_effect=hold)
        self.t.move("left_observe", "left", [self.q[:7]])
        self.assertFalse(g.in_transit)
        self.assertEqual(self.p.scene_resumes, 2)
        self.p.arm["left"].publish.assert_not_called()
        self.p.arm["right"].publish.assert_not_called()
        self.p.finger.publish.assert_not_called()

    def test_static_map_rechecks_actual_and_planned_positions_before_publish(self):
        import numpy as np

        from active.metric_lane import MetricLane
        from active.sweep import RouteSweep
        from active.vision import CORNERS
        from route import JOINTS

        def frames(q):
            hand = np.eye(4)
            hand[:3, 3] = [q[JOINTS[0]], 0, 0.5]
            return {"openarm_body_link0": np.eye(4), "openarm_left_hand": hand}

        project = NS(
            links=[("openarm_left_hand", CORNERS * 0.01)],
            model=NS(frames=frames),
            lf=0.0,
        )
        self.t.sweep = RouteSweep(
            project,
            {"base_from_chest": np.eye(4)},
            [self.q, (0.3,) + self.q[1:]],
            False,
        )
        lane = self.t.metric = MetricLane("capture", Mock())
        self.t.vision.project.bag = self.t.vision.released = None
        lane.sync_context(False, None)
        for x in (650, 150):
            scene = {"boxes_mm": [[x, -20, 480, x + 40, 20, 520]], "stamp_ns": 1}
            lane.accept(scene)
            lane.current = Mock(return_value=scene)
            if x == 650:
                self.send()
            else:
                with self.assertRaisesRegex(LiftStop, "openarm_left_hand"):
                    self.send()
        self.p.arm["left"].publish.assert_called_once()
        self.p.arm["right"].publish.assert_not_called()


class EmptyTrialTests(unittest.TestCase):
    def test_no_pickup_or_fixture_substitution(self):
        from active.observer_trial import TRIAL, verify_mode

        req = {"attended_observer": TRIAL, "active": True, "rgb_only": True, "lift_only": True}
        verify_mode(req, True)
        with self.assertRaises(ValueError):
            verify_mode(req, False)
        for changes in (
            {"synthetic_fixture": True},
            {"slots": []},
            {"lift_only": False},
            {"attended_observer": "other"},
        ):
            with self.assertRaises(ValueError):
                verify_mode({**req, **changes}, True)

    def trial(self):
        task = NS(
            node=NS(mock=False, hand_guard=Mock()),
            loaded=False,
            player=NS(grip=None, lease=NS(resume=b"RESUME-DEAD"), wait=Mock()),
            vision=Mock(),
            rest=(0.0,) * 15,
            move=Mock(),
        )
        task.vision.fresh_pair.return_value = (10, 12)
        return task, {"path": [[0.0] * 7, [0.1] * 7, [0.2] * 7]}

    def test_return_requires_new_code_and_reverses_only_left(self):
        from active.observer_trial import observe_and_return

        task, view = self.trial()
        task.player.wait.side_effect = lambda _: setattr(
            task.player.lease, "resume", b"RESUME-ABCD"
        )
        with patch("active.observer_trial.secrets.token_hex", return_value="abcd"):
            self.assertEqual(
                observe_and_return(task, view, Mock()), "observer_returned"
            )
        task.player.wait.assert_called_once()
        self.assertEqual(
            [c.args[1] for c in task.move.call_args_list], ["left", "left"]
        )
        self.assertEqual(task.move.call_args.args[2], [[0.1] * 7, [0.0] * 7])

    def test_hold_does_not_return_on_lost_camera_or_hand(self):
        from active.observer_trial import observe_and_return

        for lost in (True, False):
            task, view = self.trial()
            if lost:
                task.vision.fresh_pair.return_value = None
            task.player.wait.side_effect = HandStop("veto")
            with self.assertRaises(RuntimeError):
                observe_and_return(task, view, Mock())
            task.move.assert_called_once()

    def test_hand_while_parked_invalidates_code_and_blocks_publication(self):
        from active.observer_trial import wait_for_return
        from active.hand_stop import GuardedPublisher

        task, _ = self.trial()
        guard = task.node.hand_guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.observing = True
        guard.check = Mock()
        raw = Mock()
        task.player.feedback = Mock(return_value=((0.,)*15, (0.,)*15))
        codes = []
        def on_report(name, **kw):
            if name == "observer_raised":
                codes.append(kw["return_code"])
        def step(_):
            t = task.player.wait.call_count * 250_000_000
            self.assertLess(task.player.wait.call_count, 20)
            guard.last, guard.sam_stamp = [t, t], t - 1
            guard.assess([[1, 1, 5, 5]] if t <= 500_000_000 else [])
            with self.assertRaises(HandStop):
                GuardedPublisher(guard, raw).publish(None)
            task.player.lease.resume = codes[-1].encode()
        task.player.wait.side_effect = step
        with patch("active.observer_trial.time.time_ns", side_effect=lambda: guard.last[0]), \
             patch("active.observer_trial.secrets.token_hex", side_effect=["1234", "abcd"]):
            wait_for_return(task, on_report)
        self.assertEqual(codes, ["RESUME-1234", "RESUME-ABCD"])
        self.assertFalse(guard.waiting_return)
        self.assertIsNone(task.player.lease.resume)
        raw.publish.assert_not_called()
        with self.assertRaises(HandStop):
            guard.assess([[1, 1, 5, 5]])

    def test_no_right_phase_or_contact(self):
        t = Active(NS(mock=False), (0.0,) * 15, [])
        t.observer_trial = True
        for phase, side in (
            ("right_approach", "right"),
            ("left_aim", "right"),
            ("grasp", "left"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Only empty"):
                t.move(phase, side, [])
