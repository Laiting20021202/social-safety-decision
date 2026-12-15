import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

from native import Native, StaleJointFeedback, elbow_telemetry, feedback_sample, joint_state_effort
from route import JOINTS, LEFT_FINGER


class StartupFeedbackTests(unittest.TestCase):
    def test_torque_is_matched_by_joint_name_and_source_stamp(self):
        stamp = 10_000_000_000
        msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)),
                              name=['j2', 'finger', 'j1'], effort=[-.4, 0., 0.])
        names = ['j1', 'j2', 'j3']
        samples = [(0, msg)]
        self.assertEqual(joint_state_effort(samples, names, stamp+25_000_000),
                         {'stamp_ns': stamp, 'nm': [0., -.4, None]})
        self.assertIsNone(joint_state_effort(samples, names, stamp+25_000_001))
        newer = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=40_000_000)),
                                name=msg.name, effort=[3., 0., 2.])
        self.assertEqual(joint_state_effort([*samples, (0, newer)], names, stamp+5_000_000)['nm'],
                         [0., -.4, None])
        msg.effort[0] = float('nan')
        self.assertEqual(joint_state_effort(samples, names, stamp)['nm'], [0., None, None])
        msg.name[1] = 'j2'
        self.assertIsNone(joint_state_effort(samples, names, stamp))
        msg.effort = []
        self.assertIsNone(joint_state_effort(samples, names, stamp))

    def setUp(self):
        self.now = 10.
        self.node = Mock(joint_reader_error=None, start_wire_stamps=(), stage='startup', startup_pose=None, check_driver=None, fixture_width=None, wire=None)
        self.node._check_supported_sample = lambda q,v: Native._check_supported_sample(self.node, q, v)
        self.node._read_state = lambda: Native._read_state(self.node)
        self.node.get_clock.return_value.now.side_effect = lambda: SimpleNamespace(nanoseconds=round(self.now*1e9))
        self.joints(self.now - .945)
        self.node.pump.side_effect = self.advance

    def test_elbow_diagnostics_use_named_recent_joint_state_only(self):
        msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)),
                              name=["other", "openarm_right_joint4"], position=[1., -.001335],
                              velocity=[], effort=[.1, .62])
        self.assertEqual(elbow_telemetry((0, msg), 10.01),
                         dict(t=10., position=-.001335, effort=.62))
        self.assertIsNone(elbow_telemetry((0, msg), 10.2))
        msg.velocity = [0., .002]
        msg.effort[1] = float("nan")
        self.assertEqual(elbow_telemetry((0, msg), 10.01),
                         dict(t=10., position=-.001335, velocity=.002))
        msg.name[0] = msg.name[1]
        self.assertIsNone(elbow_telemetry((0, msg), 10.))

    def joints(self, stamp):
        sec, ns = divmod(round(stamp*1e9), 10**9)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=ns))
        names = (*JOINTS, LEFT_FINGER)
        self.node.last = self.now, SimpleNamespace(header=header, name=names, position=[0.]*16, velocity=[0.]*16)

    def advance(self, dt):
        self.now += dt

    def read(self, **kwargs):
        with patch('native.time.monotonic', side_effect=lambda: self.now), patch('native.report'):
            return Native.state(self.node, **kwargs)

    def test_inventory_gap_then_backlog_then_two_fresh_frames(self):
        stamps = iter([9.10, 9.40, 10.05, 10.05, 10.10])
        def pump(dt):
            self.advance(dt)
            self.joints(next(stamps))
        self.node.pump.side_effect = pump
        self.assertEqual(self.read()[0], 10100000000)
        self.assertEqual(self.node.pump.call_count, 5)

    def test_one_repeated_or_no_new_frame_cannot_restart(self):
        for repeat in (False, True):
            with self.subTest(repeat=repeat):
                self.joints(self.now-.945)
                frozen = self.now
                def pump(dt):
                    self.advance(dt)
                    if repeat:
                        self.joints(frozen)
                self.node.pump.side_effect = pump
                with self.assertRaisesRegex(StaleJointFeedback, 'two fresh'):
                    self.read()

    def test_new_frames_away_from_support_do_not_resume(self):
        self.node.startup_pose = [.15] + [0.]*14
        def pump(dt):
            self.advance(dt)
            self.joints(self.now)
        self.node.pump.side_effect = pump
        with self.assertRaisesRegex(RuntimeError, 'left the measured support pose'):
            self.read()

    def test_supervised_green_wait_survives_multisecond_gaps_but_requires_two_new_frames(self):
        polls = []
        one_early_stamp = 10.36
        def pump(dt):
            self.advance(dt)
            if self.now >= 13.05:
                self.joints(self.now)
            elif 10.35 < self.now < 10.39:
                self.joints(one_early_stamp)
        self.node.pump.side_effect = pump
        stamp, _, _ = self.read(startup_deadline=14., poll=lambda: polls.append(self.now))
        self.assertGreaterEqual(stamp, 13070000000)
        self.assertGreater(len(polls), 100)

    def test_lost_operator_and_encoder_drift_abort_during_a_ros_gap(self):
        def stop():
            if self.now >= 10.1:
                raise RuntimeError('operator connection closed')
        with self.assertRaisesRegex(RuntimeError, 'operator connection closed'):
            self.read(startup_deadline=130., poll=stop)
        self.node.startup_pose = [0.]*15
        samples = {name:(self.now, .2 if i==1 else 0., 1, 0.) for i,name in enumerate(JOINTS)}
        self.node.wire = Mock()
        self.node.wire.current.return_value = samples
        with self.assertRaisesRegex(RuntimeError, 'CAN encoders left'):
            self.read(startup_deadline=130.)

    def test_final_gate_rejects_a_single_fresh_stamp_at_deadline(self):
        self.joints(self.now)
        with self.assertRaisesRegex(StaleJointFeedback, 'two fresh'):
            self.read(startup_deadline=10.12, poll=lambda: None, require_pair=True)

    def test_ros_pair_cannot_release_a_hold_without_each_can_id_advancing(self):
        self.node.wire = Mock()
        self.node.wire.current.side_effect = lambda **kw: {
            name:(10. if name == LEFT_FINGER else self.now, 0., 1, 0.) for name in (*JOINTS,LEFT_FINGER)}
        def pump(dt):
            self.advance(dt)
            self.joints(self.now)
        self.node.pump.side_effect = pump
        with self.assertRaisesRegex(StaleJointFeedback, 'two fresh'):
            self.read(startup_deadline=10.23)

    def test_joint_receiver_advances_without_spinning_the_motion_node(self):
        import os
        import time
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from contextlib import ExitStack
        # Only a loopback test graph. The reader has no actuator publishers.
        with patch.dict(os.environ, {'ROS_LOCALHOST_ONLY':'1'}), ExitStack() as stack:
            rclpy.init(args=[], domain_id=203)
            stack.callback(rclpy.try_shutdown)
            native = Native(True)
            stack.callback(native.destroy_node)
            source = Node('offline_joint_source')
            stack.callback(source.destroy_node)
            pub = source.create_publisher(JointState, '/joint_states', 1)
            for value in (.01, .02):
                end = time.monotonic()+3.
                while time.monotonic() < end:
                    msg = JointState(position=[value])
                    msg.header.stamp = source.get_clock().now().to_msg()
                    pub.publish(msg)
                    time.sleep(.012)
                    if native.last and native.last[1].position[0] == value:
                        break
                else:
                    self.fail('dedicated joint reader did not advance while the motion executor was idle')

    def test_timed_retiming_sample_and_can_safety_positions_are_distinct(self):
        self.node.stage = 'bag1/carry_to_shelf'
        self.joints(self.now)
        self.node.last[1].position[8] = .060
        self.node.last[1].velocity[8] = .041
        self.node.wire = Mock()
        arm = {n: (self.now - .06, .057 if i == 8 else 0., 1, .0)
               for i, n in enumerate((*JOINTS, LEFT_FINGER))}
        self.node.wire.current.return_value = arm
        stamp, q, v = self.read()
        self.assertEqual(q[8], .057)
        self.assertEqual(v[8], .041)
        timed_stamp, timed_q, timed_v = self.node.encoder_sample
        self.assertEqual(timed_stamp, stamp)
        self.assertEqual(timed_q[8], .060)
        self.assertEqual(timed_v[8], .041)

    def test_wire_fault_and_future_stamps_are_immediate(self):
        self.node.wire = Mock()
        self.node.wire.current.side_effect = RuntimeError('drive fault')
        with self.assertRaisesRegex(RuntimeError, 'drive fault'):
            self.read()
        self.node.pump.assert_not_called()
        self.node.wire = None
        self.joints(self.now + .4)
        with self.assertRaisesRegex(RuntimeError, 'future'):
            self.read()
        self.node.pump.assert_not_called()

    def test_workstation_uses_advancing_due_samples_with_a_26ms_driver_lead(self):
        self.node.ros_only = True
        self.node.recent_joint_states = deque(maxlen=512)

        def arrive():
            self.joints(self.now + .026)
            msg = self.node.last[1]
            msg.effort = [0.] * 16
            msg.position[0] = self.now - 10.
            self.node.recent_joint_states.append(self.node.last)

        def pump(dt):
            self.advance(dt)
            arrive()

        self.node.pump.side_effect = pump
        arrive()
        stamp, pose, _ = self.read(require_pair=True)
        self.assertEqual(stamp, 10_046_000_000)
        self.assertAlmostEqual(pose[0], .020)
        self.node.stage = 'bag1/right_approach'
        pump(.02)
        stamp, pose, _ = self.read()
        self.assertEqual(stamp, 10_066_000_000)
        self.assertAlmostEqual(pose[0], .040)

    def test_buffered_controller_feedback_enforces_delivery_age_and_gross_clock_fault(self):
        self.joints(9.999)
        samples = deque([(9.70, self.node.last[1])])
        self.joints(10.026)
        samples.append(self.node.last)
        with patch('native.time.monotonic', return_value=10.):
            with self.assertRaisesRegex(StaleJointFeedback, 'received 0.300'):
                feedback_sample(samples, 10_000_000_000, 'left controller feedback', remote=True)
            self.joints(10.081)
            samples.append(self.node.last)
            with self.assertRaisesRegex(RuntimeError, 'future'):
                feedback_sample(samples, 10_000_000_000, 'left controller feedback', remote=True)

    def test_motion_stale_source_or_delivery_stops_without_wait(self):
        self.node.stage = 'bag1/carry_to_shelf'
        with self.assertRaisesRegex(StaleJointFeedback, 'source 0.945'):
            self.read()
        self.joints(self.now)
        self.node.last = (self.now-.9, self.node.last[1])
        with self.assertRaisesRegex(StaleJointFeedback, 'received 0.900'):
            self.read()
        self.node.pump.assert_not_called()


def test_empty_timeout_waits_for_fresh_feedback_without_extending_half_a_second():
    for delay, recover in [(0.04, True), (0.30, False)]:
        now = [0.]
        msg = object()
        def poll():
            if now[0] < delay:
                raise StaleJointFeedback('stale', age=.254)
            return 123, msg, 0.
        node = SimpleNamespace(stage='supported_home', empty_cycle=True, _read_state=poll,
                               pump=lambda dt: now.__setitem__(0, now[0] + dt))
        with patch('native.time.monotonic', side_effect=lambda: now[0]), patch('native.report'):
            if recover:
                assert Native.state(node)[1] is msg
                assert now[0] >= delay
            else:
                with unittest.TestCase().assertRaisesRegex(StaleJointFeedback, '500 ms'):
                    Native.state(node)
                assert .245 <= now[0] <= .247
            node.empty_cycle = False
            now[0] = 0.
            with unittest.TestCase().assertRaisesRegex(StaleJointFeedback, 'stale'):
                Native.state(node)
            assert now[0] == 0.


def test_empty_sequence_watchdog_does_not_race_feedback_wait():
    from motion import Player
    pose = (0.,) * 15
    node = SimpleNamespace(empty_cycle=True, state=lambda: (100, pose, pose),
                           limits=[(-1., 1.)] * 15)
    player = Player.__new__(Player)
    player.node, player.last_stamp, player.last_stamp_change = node, 100, 0.
    player.check_control, player.startup_deadline, player.command = Mock(), None, pose
    with patch('motion.time.monotonic', return_value=.245):
        assert player.feedback(observe=False) == (pose, pose)
        node.empty_cycle = False
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'sequence stopped'):
            player.feedback(observe=False)
    node.empty_cycle = True
    with patch('motion.time.monotonic', return_value=.5):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'sequence stopped'):
            player.feedback(observe=False)
