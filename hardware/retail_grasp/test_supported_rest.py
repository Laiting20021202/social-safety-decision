import math
import os
import unittest
from unittest.mock import Mock, patch

from motion import Player, TrackingLag
from native import Native
from route import ARM, JOINTS, REST_ENCODER_BAND, REST_LIMIT_MARGIN, Stage, supported_arm_command
from startup_feedback import installed_joint_limits


class SupportedRestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = installed_joint_limits()
        cls.center = tuple((lo + hi) / 2 for lo, hi in cls.limits[:-1])

    def test_each_rotary_limit_accepts_half_a_degree_and_rejects_more(self):
        for index, (lo, hi) in enumerate(self.limits[:-1]):
            for bound, sign in ((lo, -1), (hi, 1)):
                with self.subTest(joint=JOINTS[index], bound=bound):
                    raw = list(self.center)
                    raw[index] = bound + sign * REST_LIMIT_MARGIN
                    target = supported_arm_command(raw, self.limits[:-1], previous=raw)
                    self.assertEqual(target[index], bound)
                    self.assertEqual(target[:index] + target[index+1:], self.center[:index] + self.center[index+1:])
                    raw[index] += sign * .00001
                    with self.assertRaisesRegex(RuntimeError, JOINTS[index]):
                        supported_arm_command(raw, self.limits[:-1])

    def test_two_incident_joints_use_correct_units_and_keep_raw_feedback(self):
        raw = list(self.center)
        raw[2], raw[10] = 1.5722514686808573, -.0020981155107957505
        first = list(raw)
        first[10] = -.0024795910582131597
        target = supported_arm_command(raw, self.limits[:-1], previous=first)
        self.assertEqual((target[2], target[10]), (1.570796, 0.))
        self.assertLess(raw[10], 0.)
        with self.assertRaisesRegex(RuntimeError, '14'):
            supported_arm_command((*raw, .045), self.limits)
        for bad in (float('nan'), float('inf'), self.limits[2][1] + .01):
            first[2] = bad
            with self.assertRaisesRegex(RuntimeError, JOINTS[2]):
                supported_arm_command(raw, self.limits[:-1], previous=first)
        first[2] = raw[2] - REST_ENCODER_BAND - .0001
        with self.assertRaisesRegex(RuntimeError, '仍在移動'):
            supported_arm_command(raw, self.limits[:-1], previous=first)

    def test_recorded_targets_and_prismatic_limits_are_strict(self):
        from xml.etree import ElementTree
        from route import FINGER
        root = ElementTree.Element('robot')
        for name, (lo, hi) in zip(JOINTS, self.limits):
            joint = ElementTree.SubElement(root, 'joint', name=name, type='prismatic' if name == FINGER else 'revolute')
            ElementTree.SubElement(joint, 'limit', lower=str(lo), upper=str(hi))
        node = Native.__new__(Native)
        node.xml = ElementTree.tostring(root, encoding='unicode')
        for index in (2, 10, 14):
            q = list(self.center) + [.02]
            q[index] = self.limits[index][1] + .0001
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, 'recorded_point:'):
                node.validate_route((Stage('recorded_point', (q,)),))

    def test_cycle_uses_legal_first_command_and_keeps_original_support_reference(self):
        import cycle
        from motion import execute
        node = Native.__new__(Native)
        node.xml, node.wire, node.start_wire_stamps = '<robot/>', None, ()
        node.pump = node.ready = node.evidence = node.validate_route = node.destroy_node = Mock()
        raw = [0.] * 14 + [.029]
        raw[2], raw[10] = 1.5722514686808573, -.0020981155107957505
        raw = tuple(raw)
        node.state = Mock(side_effect=[(stamp, raw, (0.,)*15) for stamp in (1, 2)])
        env = {'ROS_DOMAIN_ID':'189', 'ROS_LOCALHOST_ONLY':'1', 'OPENARM_ROUTE':'legacy', 'OPENARM_TRACKING_FILE':''}
        with patch.dict(os.environ, env), patch('sys.argv', ['cycle.py', 'rehearse']), \
                patch('cycle.rclpy.init'), patch('cycle.rclpy.try_shutdown'), patch('cycle.Native', return_value=node), \
                patch('native.joint_limits', return_value=self.limits), patch('native.report'), patch('cycle.report'), \
                patch('motion.execute') as dispatch:
            cycle.main()
        args, kwargs = dispatch.call_args
        self.assertEqual(args[1], raw)
        self.assertEqual(node.startup_pose, raw)
        start = kwargs['initial_command']
        self.assertEqual((start[2], start[10], start[-1]), (1.570796, 0., raw[-1]))
        self.assertEqual(args[2][-1].targets[-1][:-1], start[:-1])
        with patch('motion.Player', side_effect=StopIteration) as player, self.assertRaises(StopIteration):
            execute(*args, **kwargs)
        player.assert_called_once_with(node, start)

    def run_alignment(self, joint, delta, response, *, red=False):
        raw = list(self.center) + [.029]
        lo, hi = self.limits[joint]
        raw[joint] = (lo if delta < 0. else hi) + delta
        raw = tuple(raw)
        arms = supported_arm_command(raw[:-1], self.limits[:-1], previous=raw[:-1])
        player = Player.__new__(Player)
        player.command = (*arms, raw[-1])
        player.node = Mock(limits=self.limits)
        player.arm = {side: Mock() for side in ARM}
        player.finger = Mock()
        player.lease = Mock(lamp=b'GREEN')
        player.check_control = Mock()
        t = 0.

        def pump(dt):
            nonlocal t
            t += dt
            if red:
                player.lease.lamp = b'RED'

        def feedback():
            q = list(raw)
            q[joint] = response(t, raw[joint], arms[joint])
            return tuple(q), (0.,) * len(q)

        player.node.pump.side_effect = pump
        player.monitor = feedback
        self.player = player
        with patch('motion.time.monotonic', side_effect=lambda: t), patch('motion.report') as log:
            player.align_supported_start(raw, raw)
        self.assertEqual(log.call_args.args[0], 'supported_rest_recovered')
        self.assertGreaterEqual(t, 2.3)
        self.assertLess(t, 5.)
        side = 'left' if joint < 7 else 'right'
        msg = player.arm[side].publish.call_args.args[0]
        self.assertEqual(tuple(msg.joint_names), ARM[side])
        self.assertEqual(len(msg.points), 1)
        self.assertEqual(msg.points[0].positions[joint % 7], arms[joint])
        self.assertEqual(msg.points[0].time_from_start.sec, 2)
        player.arm['right' if side == 'left' else 'left'].publish.assert_not_called()
        player.finger.publish.assert_not_called()

    def test_recovery_accepts_observed_residual_and_corrects_larger_offset(self):
        self.run_alignment(10, -.0024795910582131597, lambda t, measured, target: measured)
        self.run_alignment(2, math.radians(.45), lambda t, measured, target:
                           measured + (target - measured) * min(t / 2., 1.))

    def test_immobile_larger_offset_and_operator_stop_do_not_enter_the_route(self):
        with self.assertRaisesRegex(TrackingLag, '取物尚未開始'):
            self.run_alignment(2, math.radians(.45), lambda t, measured, target: measured)
        self.player.arm['left'].publish.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'operator requested'):
            self.run_alignment(10, -.0021, lambda t, measured, target: measured, red=True)
        for arm in self.player.arm.values():
            arm.publish.assert_not_called()

    def test_in_range_start_sends_no_correction(self):
        player = Player.__new__(Player)
        player.node = Mock(limits=self.limits)
        player.command = (*self.center, .029)
        player.arm = {side: Mock() for side in ARM}
        player.align_supported_start(player.command, player.command)
        player.node.pump.assert_not_called()
        for arm in player.arm.values():
            arm.publish.assert_not_called()
