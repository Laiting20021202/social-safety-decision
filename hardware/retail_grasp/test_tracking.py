import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import BPoly

from motion import Player, TrackingLag
from tracking import ARM_TOL, MAX_LEAD, TransitLag, TrackingProgress
from route import JOINTS


class TestClock:
    def __init__(self):
        self.t = 0.

    def now(self):
        return NS(nanoseconds=round(self.t * 1e9))


class Plant:
    """Virtual clock, measured encoder, two native JTC quintics and a fixed load offset."""
    def __init__(self, initial, lag):
        self.q = np.array(initial, dtype=float)
        self.lag = np.array(lag, dtype=float)
        self.source = self.q + self.lag
        self.v = self.q * 0.
        self.reference = {}
        self.frozen = False
        self.mock = True
        self.clock = TestClock()
        self.next_stamp = 1
        self.limits = [(-3., 3.)]*14 + [(0., .044)]
        self.bus = Mock()
        self.stage = 'fold_and_raise'

    def get_clock(self):
        return self.clock

    def ready(self, held=True):
        pass

    def state(self):
        return self.next_stamp, tuple(self.q), tuple(self.v)

    def create_publisher(self, kind, topic, depth):
        def publish(msg):
            if hasattr(msg, 'data'):
                self.source[-1] = msg.data[0]
                return
            idx = JOINTS.index(msg.joint_names[0])
            base = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            ts = [base + p.time_from_start.sec + p.time_from_start.nanosec*1e-9 for p in msg.points]
            self.reference[idx] = BPoly.from_derivatives(ts, [[p.positions, p.velocities, p.accelerations] for p in msg.points])
        return NS(publish=publish)

    def pump(self, dt):
        self.clock.t += dt
        self.next_stamp += 1
        for i, curve in self.reference.items():
            self.source[i:i+7] = curve(np.clip(self.clock.t, curve.x[0], curve.x[-1]))
        delta = np.zeros_like(self.q) if self.frozen else (self.source - self.lag - self.q) * min(1., 10.*dt)
        self.q += delta
        self.v = delta/max(dt, .001)


class NativeTrackingTests(unittest.TestCase):
    def test_moderate_moving_lag_requires_advancing_aligned_feedback(self):
        pace = TransitLag()
        for ms, expected in [(0, None), (20, None), (20, None), (180, None),
                             (220, None), (280, (0, .042))]:
            result = pace.update(ms * 1_000_000, [.0], [.042], [.04], [.06])
            self.assertEqual(result, expected)
        for ms in (300, 360, 420):
            self.assertIsNone(pace.update(ms * 1_000_000, [.0], [.042], [0.], [.06]))
        self.assertIsNone(pace.update(440_000_000, [0.], [.070], [.02], [.06]))
        self.assertIsNone(pace.update(460_000_000, [0.], [.042], [.02], [-.06]))

    def test_retimed_windows_preserve_issued_commands_and_checked_geometry(self):
        from active.client import curve_samples
        from trajectory_profile import Profile, TRANSIT_RATE

        stops = [(0., 0., .01), (.32, .23, .01), (.05, .55, .01), (.44, .25, .01)]
        profile = Profile(stops[0], stops[1:], arm_rate=5.25, stop_at_knots=True)
        before_curve = profile.curve
        before_knots = profile.knots.copy()
        before_window, _ = profile.window(.14)
        before_samples = curve_samples(profile)
        assert profile.slow_after(.7)
        assert profile.slow_knot == before_knots[1]
        assert not profile.slow_after(profile.knots[1])
        window, _ = profile.window(.14)
        np.testing.assert_allclose([row[0] for row in window], [row[0] for row in before_window])
        np.testing.assert_allclose([row[1:] for row in window], [row[1:] for row in before_window])
        # Sample the exact retimed spline at the original joint-space coordinates.
        t = np.linspace(0, before_knots[-1], 300)
        warped = profile.retimed(t)
        np.testing.assert_allclose(profile.curve(warped), before_curve(t), atol=1e-10)
        np.testing.assert_allclose(profile.sample(profile.slow_knot)[1:], 0., atol=1e-9)
        for k in (1, 2, 3):
            use = t > profile.slow_knot + 1e-8
            np.testing.assert_allclose(profile.curve.derivative(k)(warped[use]),
                                       before_curve.derivative(k)(t[use]) * TRANSIT_RATE**k,
                                       atol=1e-9)
        self.assertLessEqual(len(curve_samples(profile)), len(before_samples) + len(profile.curve.x))
        assert not Profile(stops[0], stops[1:]).slow_after(.7)
        assert not Profile(stops[0], [stops[1], (.40, .20, .03)], stop_at_knots=True).slow_after(.7)

    def test_isaac_arm_time_scale_preserves_path_and_brake_tail(self):
        from trajectory_profile import Profile

        start = (0., 0., .01)
        targets = [(.32, .23, .01), (.05, .55, .01), (.44, .25, .01)]
        original = Profile(start, targets, arm_rate=5.25, stop_at_knots=True)
        fast = Profile(start, targets, arm_rate=5.25, stop_at_knots=True, arm_time_scale=1.5)
        self.assertAlmostEqual(fast.duration * 1.5, original.duration)
        self.assertAlmostEqual(fast.horizon * 1.5, original.horizon)
        self.assertAlmostEqual(fast.brake * 1.5, original.brake)
        np.testing.assert_allclose(fast.curve(original.knots/1.5), original.curve(original.knots))
        np.testing.assert_allclose(fast.window(.2/1.5)[0][-1][1], original.window(.2)[0][-1][1])
        with self.assertRaisesRegex(ValueError, "fixed finger"):
            Profile(start, [(.32, .23, .02)], arm_time_scale=1.5)

    def test_grasp_observer_accepts_recorded_residual_without_trim(self):
        actual = [0.] * 15
        actual[1] = -.5933852140077835
        target = actual.copy()
        target[1] = -.6983852140077838
        plant = Plant(actual, [0.] * 15)
        player = Player(plant, tuple(actual))
        player.active = NS(grasp_test=True, phase="left_observe",
                           checkpoint=lambda _player, q, v: (q, v))
        player.follow = Mock()
        with patch("motion.time.monotonic", side_effect=lambda: plant.clock.t):
            self.assertEqual(player.settled(tuple(target), dwell=.25), tuple(actual))
        player.follow.assert_not_called()

    def test_newly_planned_unloaded_return_uses_feedback_without_carry_trim(self):
        start = np.r_[np.zeros(14), .028]
        plant = Plant(start, np.zeros(15))
        player = Player(plant, tuple(start))
        player.active = NS(grasp_test=True, phase="return_wrist")
        player.trim[7:14] = [.015] * 7
        observed = []

        def follow(targets):
            observed.append(player.trimmed(targets[0]))

        goals = [start.copy(), start.copy()]
        goals[0][7], goals[1][7] = .08, .16
        with patch.object(player, "follow", side_effect=follow), patch.object(
                player, "monitor", return_value=(tuple(start), tuple(np.zeros(15)))):
            player.follow_grasp_waypoints(goals, "right")
        np.testing.assert_allclose(observed, goals)
        np.testing.assert_allclose(player.trim[7:14], 0.)

    def test_left_return_keeps_the_complete_planned_curve_without_knot_trim(self):
        measured = tuple(np.r_[np.linspace(-.07, .06, 14), .028])
        player = Player(Plant(measured, np.zeros(15)), (*([.18] * 14), .028))
        validate = Mock(side_effect=ValueError("natural_rest collision: shelf/wrist_camera"))
        player.active = NS(grasp_test=True, phase="natural_rest", validate=validate)
        player.trim = [.017] * 15
        player.monitor = Mock(return_value=(measured, (0.,) * 15))
        path = [(*([left] * 7), *([.18] * 7), .028) for left in (.10, .04, .00)]

        with self.assertRaisesRegex(ValueError, "shelf/wrist_camera"):
            player.follow_grasp_waypoints(path, "left")

        self.assertEqual(player.trim, [0.] * 15)
        validate.assert_called_once()
        profile = validate.call_args.args[0]
        np.testing.assert_allclose(profile.curve(profile.knots),
                                   [measured, *((*knot[:7], *measured[7:]) for knot in path)])

    def test_release_opens_at_measured_arm_pose_without_press_trim(self):
        from active.shelf_stop import RecheckRelease

        measured = tuple(np.r_[np.linspace(-.07, .06, 14), .010])
        goal = (*measured[:7], *([.18] * 7), .028)
        player = Player(Plant(measured, np.zeros(15)), (*goal[:-1], .010))
        player.active = NS(grasp_test=True, phase="release_on_shelf")
        player.trim[7:14] = [-.017] * 7
        player.monitor = Mock(return_value=(measured, (0.,) * 15))
        player.at_pose = Mock(return_value=True)
        player.follow = Mock()

        player.follow_grasp_waypoints([goal], "right")

        self.assertEqual(player.command, measured)
        player.follow.assert_called_once_with([(*measured[:-1], .028)])
        self.assertEqual(player.trim[:14], [0.] * 14)

        player.follow.reset_mock()
        player.at_pose.return_value = False
        with self.assertRaises(RecheckRelease):
            player.follow_grasp_waypoints([goal], "right")
        player.follow.assert_not_called()

    def test_grasp_waypoints_use_encoder_start_and_carry_trim_to_next_command(self):
        start = np.r_[np.zeros(14), .012]
        lag = np.zeros(15)
        lag[8] = .12
        plant = Plant(start, lag)
        plant.stage = "bag1/taught_start"
        player = Player(plant, tuple(start))
        spans = []
        player.trim[:7] = [.03] * 7

        def validate(path):
            spans.append((path.curve(0.), plant.q.copy(), path.curve(path.duration)))
            return True

        player.active = NS(grasp_test=True, phase="taught_start", lift_guard=None, sweep=None,
                           validate=validate, checkpoint=lambda _player, q, v: (q, v))
        goals = [start.copy() for _ in range(3)]
        for index, goal in enumerate(goals, 1):
            goal[8], goal[9] = index * .10, index * .04
        # One axis has the reported kind of residual, another can accept a bounded trim.
        plant.lag[9] = .045
        with patch("motion.time.monotonic", side_effect=lambda: plant.clock.t):
            player.follow_grasp_waypoints(goals, "right")
            player.settled(goals[-1])
        self.assertEqual(len(spans), 3)
        for anchor, measured, end in spans:
            np.testing.assert_allclose(anchor[:14], measured[:14])
            np.testing.assert_allclose(end[:7], measured[:7])
        self.assertGreater(spans[1][2][9], goals[1][9])
        self.assertGreater(abs(plant.q[8] - goals[-1][8]), MAX_LEAD)
        self.assertEqual(set(plant.reference), {7})

    def test_grasp_waypoint_correction_waits_for_hand_guard_and_pickup_pose(self):
        from active.hand_stop import HandStop

        pose = (0.,) * 14 + (.012,)
        plant = Plant(pose, np.zeros(15))
        player = Player(plant, pose)
        player.active = NS(grasp_test=True, phase="right_approach",
                           checkpoint=lambda _player, q, v: (q, v))
        with patch.object(player, "follow") as send, patch.object(
                player, "monitor", side_effect=[(pose, pose), (pose, pose), HandStop("hand on route")]):
            with self.assertRaises(HandStop):
                player.follow_grasp_waypoints([pose, pose], "right")
            self.assertEqual(send.call_count, 1)
        with patch.object(player, "at_pose", return_value=False), patch.object(player, "follow"), patch(
                "motion.time.monotonic", side_effect=lambda: plant.clock.t), patch("motion.report"):
            plant.tip_error = lambda *_: (.020, 0.)
            plant.tip = lambda _: np.eye(4)
            plant.precision_frames = {"pickup": np.eye(4)}
            with self.assertRaisesRegex(TrackingLag, "TCP=20.00mm"):
                player.settled(pose, precision="pickup")

    def test_responsive_encoder_may_follow_through_a_transient_lag(self):
        progress = TrackingProgress()
        self.assertFalse(progress.lagging(0., [0.], [.084]))
        self.assertFalse(progress.lagging(.14, [.010], [.090]))
        self.assertFalse(progress.lagging(.52, [.035], [.106]))
        self.assertFalse(progress.lagging(.65, [.045], [.107]))

    def test_stall_worsening_and_persistent_lag_enter_correction(self):
        for stamp, actual, target in ((.13, 0., .079), (.15, .004, .097), (.51, .035, .114)):
            with self.subTest(stamp=stamp):
                progress = TrackingProgress()
                self.assertFalse(progress.lagging(0., [0.], [.079]))
                self.assertTrue(progress.lagging(stamp, [actual], [target]))
        self.assertTrue(TrackingProgress().lagging(0., [0.], [-MAX_LEAD]))

    def test_new_joint_or_direction_starts_a_fresh_observation(self):
        progress = TrackingProgress()
        self.assertFalse(progress.lagging(0., [0., 0.], [.080, .010]))
        self.assertFalse(progress.lagging(.14, [0., 0.], [.010, .080]))
        self.assertFalse(progress.lagging(.22, [0., 0.], [.010, -.080]))
        self.assertTrue(progress.lagging(.36, [0., 0.], [.010, -.080]))

    def test_recorded_residuals_converge_with_a_responsive_actuator(self):
        examples = json.loads(Path(__file__).with_name('tracking-examples.json').read_text())
        for record in examples:
            want = np.r_[record['desired_rad'], .012]
            command = np.r_[record['last_command_rad'], .012]
            measured = np.r_[record['last_encoder_rad'], .012]
            self.assertAlmostEqual(max(abs(measured-want)), .0531, places=3)
            plant = Plant(measured, command-measured)
            # Use deployment time scaling on the virtual clock, without a real operator pipe.
            plant.mock = False
            with patch('motion.Heartbeat'), patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
                player = Player(plant, tuple(command))
                player.trim = (command - want).tolist()
                q = player.settled(tuple(want))
                self.assertLessEqual(max(abs(q-want)), ARM_TOL)
                self.assertGreaterEqual(sum(c.args[0]=='endpoint_trim' for c in log.call_args_list), 2)
                self.assertLessEqual(max(abs(plant.source-plant.q)), MAX_LEAD)
                self.assertEqual(player.trim[-1], 0.)

    def test_stalled_encoder_and_stale_feedback_hold_the_current_stage(self):
        want = np.r_[np.zeros(14), .012]
        measured = want.copy()
        measured[3] -= .079
        plant = Plant(measured, want-measured)
        plant.frozen = True
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(want))
            with self.assertRaisesRegex(TrackingLag, 'did not converge'):
                player.settled(tuple(want))
            self.assertEqual(sum(c.args[0]=='endpoint_trim' for c in log.call_args_list), 1)
            self.assertLessEqual(plant.source[3]-plant.q[3], MAX_LEAD + 1e-8)
            plant.state = lambda: (0, tuple(measured), tuple(measured*0.))
            with self.assertRaisesRegex(RuntimeError, 'encoder sequence stopped'):
                player.wait(.4)

    def test_transient_lag_resumes_at_next_unvisited_knot(self):
        start = np.r_[np.zeros(14), .012]
        plant = Plant(start, start*0.)
        end = start.copy()
        end[3] = .32
        middle = (start + end)/2
        original = plant.pump
        def load_step(dt):
            if 1.0 < plant.clock.t < 1.09:
                plant.lag[3] = .073
            original(dt)
        plant.pump = load_step
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(start))
            player.follow([middle, end])
            result = player.settled(tuple(end))
            self.assertTrue(any(c.args[0]=='tracking_catch_up' for c in log.call_args_list))
            self.assertLessEqual(max(abs(end-result)), ARM_TOL)

    def test_large_transient_error_waits_for_motion_and_resumes_the_trim(self):
        initial = np.r_[np.zeros(14), .012]
        measured = initial.copy()
        measured[3] -= .15
        plant = Plant(measured, initial - measured)
        pump = plant.pump
        def recover(dt):
            if plant.clock.t > .65:
                plant.lag[3] = 0.
            pump(dt)
        plant.pump = recover
        goal = initial.copy()
        goal[3] = .016
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(initial))
            player.follow([goal], correcting=True)
            result = player.settled(tuple(goal))
            self.assertLess(abs(result[3] - goal[3]), ARM_TOL)
            self.assertTrue(any(c.args[0] == 'waiting_for_encoder_response' for c in log.call_args_list))

    def test_late_refresh_brakes_then_visits_the_turn_at_a_reduced_travel_rate(self):
        from trajectory_profile import Profile, TRAVEL_RATE
        start = np.r_[np.zeros(14), .012]
        turn = start.copy()
        turn[10] = .22
        end = start.copy()
        end[10] = -.12
        plant = Plant(start, start*0.)
        plant.mock, plant.stage = False, 'bag1/carry_to_shelf'
        original = plant.pump
        delay = [True]
        visited = []

        def delayed_pump(dt):
            if delay[0] and plant.clock.t >= .90:
                delay[0] = False
                # Native JTC follows its last window and brakes while the
                # application misses an update. The next encoder sample is fresh.
                for _ in range(18):
                    original(.020)
            original(dt)
            visited.append(plant.q[10])

        plant.pump = delayed_pump
        with patch('motion.Heartbeat'), patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), \
                patch('motion.Profile', wraps=Profile) as profile, patch('motion.report') as log:
            player = Player(plant, tuple(start))
            player.taught = True
            player.follow([turn, end])
            measured = player.settled(tuple(end))
        catches = [call for call in log.call_args_list if call.args[0] == 'tracking_catch_up']
        self.assertTrue(any(call.kwargs['reason'] == 'window_elapsed' for call in catches))
        rates = [call.kwargs['arm_rate'] for call in profile.call_args_list]
        self.assertEqual(rates[0], TRAVEL_RATE)
        self.assertIn(TRAVEL_RATE * .75, rates)
        self.assertGreater(max(visited), turn[10] - ARM_TOL)
        np.testing.assert_allclose(measured, end, atol=ARM_TOL)

    def test_opening_waits_for_measured_shelf_pose(self):
        start = np.r_[np.zeros(14), .009]
        open_target = start.copy()
        open_target[-1] = .028
        plant = Plant(start, np.zeros_like(start))
        # A transient pose disagreement recovers while the gripper stays put.
        plant.tip_error = lambda q, _: (.009 if .30 < plant.clock.t < .80 else 0., 0.)
        widths = []
        pump = plant.pump
        def observe(dt):
            pump(dt)
            if .40 < plant.clock.t < .75:
                widths.append(plant.source[-1])
        plant.pump = observe
        with patch('motion.time.monotonic', side_effect=lambda:plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(start))
            player.seated = True
            player.seat_anchor = tuple(start)
            player.follow([open_target])
            self.assertTrue(any(c.args[0]=='shelf_pose_catch_up' for c in log.call_args_list))
            self.assertGreater(len(widths), 3)
            self.assertLess(np.ptp(widths), 1e-8)
            self.assertAlmostEqual(player.command[-1], .028)

    def test_captured_seat_error_with_a_straight_elbow_converges_at_the_tool(self):
        import xacro
        from ament_index_python.packages import get_package_share_directory
        from kinematics import Model, ToolCorrection, tip_error
        from route import LEFT_FINGER, SHELF
        from taught import load_route, stages_from_recording
        from tracking import TRIM_STEP
        from xml.etree import ElementTree
        source = Path(get_package_share_directory('openarm_description')) / 'urdf/robot/v10.urdf.xacro'
        xml = xacro.process_file(str(source), mappings={'arm_type':'v10','bimanual':'true'}).toxml()
        root, model = ElementTree.fromstring(xml), Model(xml)
        limits = [tuple(float(root.find(f"./joint[@name='{n}']/limit").get(k)) for k in ('lower','upper')) for n in JOINTS]
        route = load_route()
        stages = stages_from_recording(route, (0.,)*15)
        target = np.array(next(s for s in stages if s.packet == 1 and s.name == 'seat_on_shelf').targets[-1])
        actual = target.copy()
        actual[7:14] = [.52853437,.22983902,-1.540589,.00858320,.81883726,.69600214,.46711681]
        reference = [.5702303,.21806188,-1.5294118,.000002,.83866203,.68942669,.47131084]
        trim = np.zeros(15)
        trim[7:14] = np.array(reference) - target[7:14]
        def tip(q):
            return model.frames(dict(zip((*JOINTS,LEFT_FINGER), (*q,0.))))[SHELF['tip_link']]
        goal = np.array(route['packets'][0]['precision']['seat'])
        self.assertAlmostEqual(tip_error(tip(actual), goal)[0], .007109, places=5)
        measured_start = actual.copy()
        commanded_start = target + trim
        servo = ToolCorrection()
        for _ in range(5):
            new = servo.step(tip, goal, target, actual, trim, limits, ARM_TOL, TRIM_STEP, MAX_LEAD)
            delta = np.array(new) - trim
            self.assertLessEqual(max(abs(delta)), TRIM_STEP+1e-8)
            self.assertTrue(np.allclose(delta[:7],0.) and delta[-1] == 0.)
            delta[10] = 0.  # elbow already at its lower stop
            delta[8] *= .30
            actual += .75 * delta
            trim = np.array(new)
            distance, angle = tip_error(tip(actual), goal)
            if distance <= .004 and angle <= .03491:
                break
        self.assertLessEqual(distance, .004)
        self.assertLessEqual(angle, .03491)
        self.assertLessEqual(max(abs(actual[:14]-target[:14])), ARM_TOL)

        # Exercise the same native endpoint loop and shelf dwell as the real run.
        plant = Plant(measured_start, commanded_start-measured_start)
        plant.mock, plant.stage = False, 'bag1/seat_on_shelf'
        plant.limits, plant.tip, plant.precision_frames = limits, tip, {'seat': goal}
        plant.tip_error = lambda q, key: tip_error(tip(q), plant.precision_frames[key])
        response = np.full(15, .75)
        response[10], response[8], response[-1] = 0., .225, 1.
        pump = plant.pump

        def partial_response(dt):
            previous = plant.q.copy()
            pump(dt)
            equilibrium = measured_start + response * (plant.source-commanded_start)
            delta = (equilibrium-previous)*min(1., 10.*dt)
            plant.q = previous + delta
            plant.v = delta / dt

        plant.pump = partial_response
        with patch('motion.Heartbeat'), patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(commanded_start))
            player.trim = (commanded_start-target).tolist()
            result = player.settled(tuple(target), dwell=1.2, precision='seat')
            distance, angle = plant.tip_error(result, 'seat')
            self.assertLessEqual(distance, .004)
            self.assertLessEqual(angle, .03491)
            self.assertGreaterEqual(sum(c.args[0] == 'endpoint_trim' for c in log.call_args_list), 2)
            self.assertAlmostEqual(plant.source[-1], commanded_start[-1])

    def test_taught_retiming_preserves_waypoints_finger_limits_and_short_stop(self):
        from taught import load_route, stages_from_recording
        from trajectory_profile import (Profile, ARM_SPEED, ARM_ACCEL, ARM_JERK, FINGER_SPEED,
                                        FINGER_ACCEL, FINGER_JERK, CONTACT_RATE, TRAVEL_RATE, SEAT_RATE,
                                        RAMP_RATE_LIMIT, taught_arm_rate)
        from tracking import PAUSE_LEAD
        start = (0.,)*14 + (.006,)
        old = previous = new = 0.
        for stage in stages_from_recording(load_route(), start):
            rate = 1. if stage.name == 'grasp' else taught_arm_rate(stage.name)
            prior = min(rate, CONTACT_RATE)
            path = Profile(start, stage.targets, arm_rate=rate)
            earlier = Profile(start, stage.targets, arm_rate=prior)
            old += Profile(start, stage.targets).duration
            previous += earlier.duration
            new += path.duration
            if rate != TRAVEL_RATE:
                self.assertAlmostEqual(path.duration, earlier.duration)
            if stage.name == 'carry_to_shelf':
                self.assertGreater(earlier.duration/path.duration, 1.3)
            self.assertLess(ARM_SPEED*rate*(path.horizon + path.brake/2), PAUSE_LEAD)
            for t in np.linspace(0., .95*path.duration, 12):
                points, _ = path.window(t)
                self.assertLess(max(abs(points[-1][1][:-1]-path.curve(t)[:-1])), PAUSE_LEAD)
                np.testing.assert_allclose(points[-1][2:], 0., atol=1e-8)
            np.testing.assert_allclose(path.curve(path.knots), [start,*stage.targets], atol=1e-10)
            ts = np.unique(np.r_[np.linspace(0.,path.duration,400),path.curve.x])
            for i,(arm,finger) in enumerate(zip((ARM_SPEED,ARM_ACCEL,ARM_JERK),(FINGER_SPEED,FINGER_ACCEL,FINGER_JERK)),1):
                derivative = abs(path.curve.derivative(i)(ts))
                scale = rate if i == 1 else min(rate, RAMP_RATE_LIMIT)**i
                self.assertLessEqual(derivative[:,:14].max(), arm*scale + 1e-7)
                self.assertLessEqual(derivative[:,-1].max(), finger+1e-7)
            start = stage.targets[-1]
        self.assertGreater(old/new, 3.)
        self.assertGreater(previous/new, 1.2)
        self.assertEqual(TRAVEL_RATE / CONTACT_RATE, 1.5)
        self.assertEqual(taught_arm_rate('seat_on_shelf'), SEAT_RATE)

    def test_missing_third_release_is_rejected_before_the_first_motion(self):
        from taught import load_route, stages_from_recording
        data = load_route()
        segments = data['packets'][2]['segments']
        segments[:] = [s for s in segments if s['name'] != 'open']
        with self.assertRaisesRegex(ValueError, 'Packet 3'):
            stages_from_recording(data, (0.,) * 15)

    def test_registered_route_holds_until_release_and_has_three_separate_grasps(self):
        from taught import load_route, stages_from_recording
        from route import PINCH
        data = load_route()
        rest = tuple(np.zeros(15))
        stages = stages_from_recording(data, rest)
        self.assertEqual(stages[-1].targets[-1][:-1], rest[:-1])
        for i in (1,2,3):
            packet = [s for s in stages if s.packet == i]
            names = [s.name for s in packet]
            self.assertEqual(names.count('grasp'), 1)
            self.assertEqual(names.count('release_on_shelf'), 1)
            release = names.index('release_on_shelf')
            self.assertEqual(names[release-1], 'seat_on_shelf')
            self.assertTrue(all(q[-1] == PINCH for s in packet[names.index('grasp'):release] for q in s.targets))
            self.assertEqual(packet[release].targets[-1][:-1], packet[release-1].targets[-1][:-1])
            self.assertGreater(packet[release].targets[-1][-1], PINCH)
        self.assertLess(data['grasp_offset_packet_m'][2], 0.)

if __name__ == '__main__':
    unittest.main()


def test_measured_dwell_resolves_small_latched_velocity_and_rejects_real_motion():
    from types import SimpleNamespace
    from motion import Player

    moving = [0.] * 15
    moving[12] = .076
    pose = [0.] * 14
    player = Player.__new__(Player)
    player.active = SimpleNamespace(grasp_test=True)
    player.last_stamp = 400_000_000
    player.arm_samples = [(i*50_000_000, pose.copy()) for i in range(9)]
    assert player.arm_stationary(moving, .045)
    moving[12] = .31
    assert player.arm_stationary(moving, .045)
    player.arm_samples[4][1][12] = .002
    assert not player.arm_stationary(moving, .045)
    player.arm_samples = player.arm_samples[-3:]
    assert not player.arm_stationary(moving, .045)
