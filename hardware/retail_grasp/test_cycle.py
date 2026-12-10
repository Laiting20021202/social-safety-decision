from contextlib import redirect_stderr
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cycle as trial
from host import claim_run, require_heartbeat
from motion import Heartbeat, Player, TrackingLag, execute
from grip import Grip, FIRM_LEAD, PRELOAD, FIRM_SHAFT
from trajectory_profile import Profile, ARM_SPEED, ARM_ACCEL, ARM_JERK, FINGER_SPEED, FINGER_ACCEL, FINGER_JERK, HORIZON, BRAKE
import numpy as np
from route import APPROACH, JOINTS, LEFT_FINGER, LEFT_START, LEFT_VIEW, OPEN, PINCH, RIGHT_START, RECORDED, CONTROLLER, GRIPPER, cycle
from viewer import LiveView, marker, Marker
from wire import BUS, checked, decode


class TrialTests(unittest.TestCase):
    def test_one_pick_place_release_and_supported_return(self):
        rest = (0.,) * 7
        stages = cycle(rest, rest, .025)
        route = {s.name: s.targets for s in stages}
        self.assertEqual(route['isaac_start'], (LEFT_START + RIGHT_START + (OPEN,),))
        self.assertEqual(route['left_alternate_view'], (LEFT_VIEW + RIGHT_START + (OPEN,),))
        self.assertEqual(tuple(p[7:14] for p in route['right_approach']), APPROACH)
        names = list(route)
        self.assertEqual(names[names.index('grasp'):names.index('withdraw_from_shelf') + 1],
                         ['grasp','lift','carry_to_shelf','seat_on_shelf','release_on_shelf','withdraw_from_shelf'])
        for name in ('grasp','lift','carry_to_shelf','seat_on_shelf'):
            self.assertTrue(all(q[-1] == PINCH for q in route[name]))
        self.assertEqual(route['release_on_shelf'][0][7:14], RECORDED['place'][-1])
        self.assertEqual(route['release_on_shelf'][0][:-1], route['seat_on_shelf'][-1][:-1])
        self.assertTrue(all(q[-1] == OPEN for name in names[names.index('release_on_shelf'):] for q in route[name]))
        self.assertEqual(stages[-1].targets, (rest + rest + (OPEN,),))
        start = rest + rest + (.025,)
        for stage in stages:
            path = Profile(start, stage.targets, ARM_SPEED, FINGER_SPEED)
            for order, arm, gripper in [(1,ARM_SPEED,FINGER_SPEED),(2,ARM_ACCEL,FINGER_ACCEL),
                                         (3,ARM_JERK,FINGER_JERK)]:
                # Include both one-sided limits at every internal knot.
                times = np.clip(np.r_[np.linspace(0., path.duration, 500), path.knots-1e-9, path.knots], 0., path.duration)
                values = abs(path.curve.derivative(order)(times))
                self.assertLessEqual(values[:,:-1].max(), arm + 1e-9)
                self.assertLessEqual(values[:,-1].max(), gripper + 1e-9)
            for knot, q in zip(path.knots, (start, *stage.targets)):
                np.testing.assert_allclose(path.sample(knot)[0], q, atol=1e-10)
            np.testing.assert_allclose(path.sample(0)[1:], 0., atol=1e-9)
            np.testing.assert_allclose(path.sample(path.duration)[1:], 0., atol=1e-9)
            start = stage.targets[-1]

    def test_overlap_matches_the_original_curve_through_an_intermediate_knot(self):
        path = Profile((0.,.02), [(0.25,.02),(.55,.02)], .12, .01)
        knot = path.knots[1]
        self.assertGreater(path.sample(knot)[1][0], .01)
        for derivative in (1,2):
            np.testing.assert_allclose(path.sample(knot-1e-7)[derivative],
                                       path.sample(knot+1e-7)[derivative], atol=1e-6)
        from scipy.interpolate import BPoly
        for now in (knot-.23, knot-.13):
            window, covered = path.window(now)
            t = [v[0] for v in window]
            reconstructed = BPoly.from_derivatives(t, [list(v[1:]) for v in window])
            phases = np.linspace(now, covered, 31)
            np.testing.assert_allclose(reconstructed(phases), path.curve(phases), atol=1e-9)
            self.assertLessEqual(t[-1]-now, HORIZON + BRAKE + 1e-9)
            np.testing.assert_allclose(window[-1][2:], 0., atol=1e-9)

    def test_physical_trial_requires_the_lab_domain_before_handover(self):
        for domain, reason in [('0', 'ROS domain 4'), ('88', 'ROS domain 4'), ('4', 'supported site handover')]:
            with self.subTest(domain=domain), patch.dict('os.environ', ROS_DOMAIN_ID=domain, OPENARM_SITE_READY='0'), \
                    patch('sys.argv', ['cycle.py', 'run']), patch('cycle.Native') as native:
                message = io.StringIO()
                with redirect_stderr(message), self.assertRaises(SystemExit):
                    trial.main()
                self.assertIn(reason, message.getvalue())
                native.assert_not_called()

    def test_physical_session_is_single_use_even_after_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            claim_run(path)
            with self.assertRaises(FileExistsError):
                claim_run(path)

    def test_disconnected_operator_cannot_start_a_native_launch(self):
        with patch('host.select.select', return_value=([0], [], [])), patch('host.os.read', return_value=b''):
            with self.assertRaisesRegex(RuntimeError, 'closed before native startup'):
                require_heartbeat()

    def test_motor_reply_with_kernel_timestamp_and_motor_identity(self):
        name, (t, q, state, _) = decode(b'(1796011036.832519) can0 014##5148F887FF9091F1F')
        self.assertEqual(name, 'openarm_right_joint4')
        self.assertEqual((t, state), (1796011036.832519, 1))
        self.assertAlmostEqual(q, 1.5168, places=2)
        self.assertIsNone(decode(b'(1796011036.832519) can0 014##5138F887FF9091F1F'))
        self.assertIsNone(decode(b'(1796011036.832519) can0 004##5148F887FF9091F1F'))

    def test_contact_is_confirmed_at_a_fixed_command_and_an_obstructed_empty_run_stops(self):
        for payload in ('package', 'empty'):
            with self.subTest(payload=payload):
                player = Player.__new__(Player)
                player.packet = 1
                player.grip = None
                player.command = (0.,)*14 + (.0225,)
                player.node = Mock(mock=False)
                player.finger = Mock()
                clock = [1.]
                stopped = []
                width_on_object = .005826

                def pump(dt):
                    clock[0] += dt

                def measure():
                    command = player.command[-1]
                    width = max(command, width_on_object)
                    deflection = width - command
                    torque = -.125 + 130.*deflection
                    player.node.finger_sample = (clock[0], width, torque)
                    if (torque >= FIRM_SHAFT if payload == 'package' else deflection >= .0015):
                        stopped.append((clock[0], command))
                    self.assertLessEqual(deflection, (FIRM_LEAD if payload == 'package' else PRELOAD) + 1e-9)
                    return (*player.command[:-1], width), (0.,)*15

                player.node.pump.side_effect = pump
                player.monitor = measure
                with patch('motion.time.monotonic', side_effect=lambda: clock[0]), patch('motion.report'):
                    if payload == 'package':
                        hold = player.close_at_pickup(payload)
                        self.assertEqual(hold, player.command[-1])
                        self.assertEqual(player.grip.width, width_on_object)
                    else:
                        with self.assertRaisesRegex(TrackingLag, '--payload package'):
                            player.close_at_pickup(payload)
                        self.assertIsNone(player.grip)
                self.assertGreaterEqual(stopped[-1][0] - stopped[0][0], .40)
                self.assertEqual(len({command for _, command in stopped}), 1)

    def test_workstation_hand_hold_at_finger_publication_resumes_same_grasp(self):
        from active.hand_stop import LiftHold

        player = Player.__new__(Player)
        player.packet, player.scene_resumes, player.grip = 1, 0, None
        player.command = (0.,) * 14 + (.0225,)
        player.node, player.finger = NS(ros_only=True, mock=False), Mock()
        clock, waiting = 1., False
        def pump(dt):
            nonlocal clock
            clock += dt
        def measure():
            nonlocal waiting
            if waiting:
                pump(40.)
                waiting = False
                player.scene_resumes += 1
            width = max(player.command[-1], .009)
            player.node.finger_sample = (clock, width, 0.)
            return (*player.command[:-1], width), (0.,) * 15
        def send(msg):
            nonlocal waiting
            if player.scene_resumes == 0:
                waiting = True
                raise LiftHold("hand at closing fingers")
        player.node.pump, player.monitor = pump, measure
        player.finger.publish.side_effect = send
        with patch("motion.time.monotonic", side_effect=lambda: clock), patch("motion.report"):
            hold = player.close_at_pickup("package")
        self.assertEqual(player.scene_resumes, 1)
        self.assertEqual(player.grip.width, .009)
        self.assertEqual(hold, player.command[-1])

    def test_taught_pouch_rejects_the_operator_confirmed_missed_pickup(self):
        contact = Grip([-.1245], min_width=.0045, closing_from=.0215)
        self.assertFalse(any(contact.acquire((20 + i*.05, .02113, .1734), .019596) for i in range(40)))
        self.assertFalse(any(contact.acquire((22 + i*.05, .021, .66), .0155) for i in range(20)))
        self.assertTrue(any(contact.acquire((24 + i*.05, .005826, .6471), .0002) for i in range(20)))
        contact.check((26., .005826, .149))
        with self.assertRaisesRegex(RuntimeError, 'contact lost'):
            contact.check((26.3, .005826, .149))

    def test_contact_confirmation_requires_contiguous_samples(self):
        grip = Grip([0.])
        for t in (0., .1, .21, 1., 1.1, 1.19):
            self.assertFalse(grip.acquire((t, .018, .3), .016))
        self.assertFalse(grip.acquire((1.29, .018, .3), .016))
        self.assertTrue(grip.acquire((1.41, .018, .3), .016))

    def test_long_straight_moves_cruise_on_the_original_line_with_exact_buffered_splines(self):
        from scipy.interpolate import BPoly
        start = np.array((0., .1, .025))
        end = np.array((1.3, -.55, .025))
        path = Profile(start, [end])
        self.assertLess(path.duration, 45.)
        self.assertEqual(len(path.knots), 2)  # catch-up indexes the original route targets
        self.assertGreater(len(path.curve.x), 2)
        sample = np.linspace(0., path.duration, 1001)
        q = path.curve(sample)
        np.testing.assert_allclose(q[:, 1], start[1] - .5*q[:, 0], atol=1e-11)
        np.testing.assert_allclose(q[:, 2], start[2], atol=1e-11)
        for order, limit in enumerate((ARM_SPEED, ARM_ACCEL, ARM_JERK), 1):
            self.assertLessEqual(np.max(abs(path.curve.derivative(order)(sample))), limit + 1e-9)
        for knot in path.curve.x[1:-1]:
            window, covered = path.window(knot - .10)
            times = np.linspace(knot - .10, covered, 31)
            poly = BPoly.from_derivatives([p[0] for p in window], [list(p[1:]) for p in window])
            np.testing.assert_allclose(poly(times), path.curve(times), atol=1e-11)

    def test_dm4310_shaft_effort_sign_and_scale(self):
        _, (_, _, state, torque) = decode(b'(1.1) can0 018##518800080083F0000')
        self.assertEqual(state, 1)
        self.assertAlmostEqual(torque, .310, places=2)

    def test_contact_requires_width_positive_load_deflection_and_distinct_frames(self):
        for width, shaft, command in [(.002,.4,.0002),(.027,-.3,.025),(.027,.02,.025),(.027,.4,.027)]:
            grip = Grip([.01, .0, -.01])
            self.assertFalse(any(grip.acquire((i*.05,width,shaft),command) for i in range(20)))
        grip = Grip([0.])
        self.assertFalse(any(grip.acquire((1.,.027,.23),.025) for _ in range(20)))
        self.assertTrue(any(grip.acquire((1+i*.05,.027,.23),.025) for i in range(1,15)))
        self.assertEqual(grip.hold,.025)
        for t in (2.,2.1,2.5):
            grip.check((t,.027,.22))
        grip.check((2.6,.02502,.005))
        with self.assertRaisesRegex(RuntimeError,'contact lost'):
            grip.check((2.85,.02502,.005))

    def test_real_acquisition_loop_with_an_unobstructed_finger_withholds_lift(self):
        player = Player.__new__(Player)
        player.grip = None
        player.packet = 0
        player.command = (0.,)*14 + (OPEN,)
        player.node = Mock(mock=True)
        player.finger = Mock()
        clock = [1.]
        player.node.pump.side_effect = lambda dt: clock.__setitem__(0, clock[0] + dt)
        def monitor():
            player.node.finger_sample = clock[0], player.command[-1], .01
            return player.command, (0.,)*15
        player.monitor = monitor
        with patch('motion.time.monotonic', side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(TrackingLag, 'no sustained package contact'):
                player.close_at_pickup('package')
        self.assertIsNone(player.grip)
        sent = [c.args[0].data[0] for c in player.finger.publish.call_args_list]
        self.assertTrue(all(a >= b for a,b in zip(sent, sent[1:])))
        self.assertLess(sent[-1], .004)

    def test_no_blind_return_or_open_on_failure(self):
        rest = (0.,)*14 + (OPEN,)
        for fail_at in ('grasp','seat_on_shelf','release_on_shelf'):
            node = Mock(mock=True)
            names = list(CONTROLLER.values()) + [GRIPPER]
            node.get_subscriptions_info_by_topic.side_effect = [[NS(node_name=n,node_namespace='/')] for n in names]
            stages = cycle(rest[:7], rest[7:14], rest[-1])
            player = Mock()
            player.grip = None
            player.monitor.return_value = rest, rest
            player.settled.side_effect = lambda target, **kw: target
            def acquired(payload):
                player.grip = NS(hold=.025, width=.027, lost=None)
                return .025
            player.close_at_pickup.side_effect = acquired
            if fail_at == 'grasp':
                player.close_at_pickup.side_effect = TrackingLag('missing package')
            elif fail_at == 'seat_on_shelf':
                def settle(target, **kw):
                    if kw.get('precision') == 'seat':
                        raise TrackingLag('seat outside tolerance')
                    return target
                player.settled.side_effect = settle
            else:
                player.check_seat.side_effect = TrackingLag('shelf moved')
            with patch('motion.Player', return_value=player), patch('motion.report') as events, \
                 patch('motion.finish_at_rest') as release:
                with self.assertRaises(TrackingLag):
                    execute(node, rest, stages, 'package')
            logged = [args.kwargs['name'] for args in events.call_args_list if args.args[0] == 'stage']
            self.assertEqual(logged[-1], fail_at)
            self.assertFalse(any(args.args[0] == 'release_at_shelf' for args in events.call_args_list))
            release.assert_not_called()

    def test_release_requires_measured_tip_translation_and_orientation(self):
        for errors, accepted in [((.0039,.034),True),((.0042,.0),False),((.001,.035),False)]:
            obj = Mock()
            obj.node.tip_error.return_value = errors
            self.assertEqual(Player.at_pose(obj, (), 'seat'), accepted)

    def test_all_sixteen_must_be_fresh_and_enabled(self):
        rows = {n: (4., 0., 1) for names in BUS.values() for n in names}
        self.assertEqual(len(checked(rows, 4.05, True)), 16)
        for row in [(3., 0., 1), (4., 0., 0), (4.,0., 8)]:
            with self.assertRaises(RuntimeError):
                checked(dict(rows, openarm_left_joint4=row), 4.05, True)

    def test_lost_connection(self):
        with patch('motion.select.select', return_value=([0],[],[])), patch('motion.os.read',return_value=b''):
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                Heartbeat(False).check()

    def test_viewer_drops_expired_wire_data_and_other_sources(self):
        n = Mock()
        n.sample = 10**9, {name:0. for name in (*JOINTS, LEFT_FINGER)}
        n.model.markers.return_value = [marker('encoders', 1, Marker.MESH_RESOURCE)]
        for source, age, expected in [('cod_snack_native_trial', 0., True),
                                      ('cod_snack_native_trial', .8, False), ('planner', 0., False)]:
            n.get_clock.return_value.now.return_value.nanoseconds = int((1.+age)*1e9)
            n.get_publishers_info_by_topic.return_value = [NS(node_name=source,node_namespace='/')]
            LiveView.draw(n)
            self.assertEqual(any(m.ns=='encoders' for m in n.pub.publish.call_args.args[0].markers), expected)
