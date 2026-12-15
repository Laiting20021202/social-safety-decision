"""Direct entry removes typed authorizations while retaining live control guards."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, mock_open, patch

import numpy as np
import host
import motion
from native import MissingDirectEndpoint, Native, TOPICS
from active.shelf_stop import TRIAL
from active.recovery import _sample
from active.worker import validate
from planner import LEFT_FINGER, FINGER, NAMES, Planning
from single import nuc


class DirectStart(unittest.TestCase):
    def test_workstation_waits_for_missing_left_controller_only_at_start(self):
        peer = NS(node_name='_NODE_NAME_UNKNOWN_', node_namespace='_NODE_NAMESPACE_UNKNOWN_',
                  endpoint_gid=bytes(range(1, 17)))
        other = NS(node_name=peer.node_name, node_namespace=peer.node_namespace, endpoint_gid=b'x' * 16)
        left = []
        node = NS(ros_only=True, owners=Mock(), pump=Mock(),
                  get_publishers_info_by_topic=lambda topic: [peer],
                  get_subscriptions_info_by_topic=lambda topic: left if topic == TOPICS['left'] else [peer])
        node.ready = lambda: Native.ready(node)
        node.direct_endpoint = lambda items, name, topic: Native.direct_endpoint(node, items, name, topic)
        with self.assertRaisesRegex(MissingDirectEndpoint, TOPICS['left']):
            node.ready()
        node.pump.side_effect = lambda seconds: left.append(peer)
        with patch('native.report'):
            Native.wait_direct_ready(node)
        node.pump.assert_called_once()
        node.pump.reset_mock()
        for invalid, reason in (([peer, other], 'found 2'), ([other], 'participant changed')):
            left[:] = invalid
            with self.assertRaisesRegex(RuntimeError, reason):
                Native.wait_direct_ready(node)
            node.pump.assert_not_called()
        left.clear()
        with patch('native.time.monotonic', side_effect=[0., 121.]), patch('native.report'):
            with self.assertRaisesRegex(MissingDirectEndpoint, 'found 0'):
                Native.wait_direct_ready(node)
        node.pump.assert_not_called()

    def test_namespaced_controller_binding_and_publishers_use_only_the_selected_robot(self):
        namespace = '/openarm_dev_lab'
        q = (0.,) * 15
        peer = bytes(range(1, 17))
        nodes = {'/joint_states': 'joint_state_broadcaster'}
        nodes.update({topic: topic.split('/')[1] for topic in TOPICS.values()})
        for side in ('left', 'right'):
            controller = f'{side}_joint_trajectory_controller'
            nodes[f'/{controller}/controller_state'] = controller

        def endpoint(topic):
            if not topic.startswith(namespace + '/'):
                raise AssertionError(f'queried the root robot at {topic}')
            return [NS(node_name=nodes[topic.removeprefix(namespace)], node_namespace=namespace,
                       endpoint_gid=peer)]

        node = NS(ros_only=True, mock=False, control_namespace=namespace, owners=Mock(), pump=Mock(),
                  get_publishers_info_by_topic=endpoint, get_subscriptions_info_by_topic=endpoint,
                  create_publisher=Mock())
        node.ready = lambda: Native.ready(node)
        node.direct_endpoint = lambda items, name, topic: Native.direct_endpoint(node, items, name, topic)
        Native.wait_direct_ready(node)
        motion.Player(node, q)
        assert {call.args[1] for call in node.create_publisher.call_args_list} == {
            namespace + topic for topic in TOPICS.values()
        }
        with self.assertRaisesRegex(RuntimeError, "Unexpected ROS endpoint"):
            Native.direct_endpoint(node, [NS(node_name='joint_state_broadcaster', node_namespace='/',
                                             endpoint_gid=peer)], 'joint_state_broadcaster',
                                   namespace + '/joint_states')

    def planning(self, left, *, active=True, right=.02):
        request = dict(active=active, scene={}, joints=dict.fromkeys(NAMES, 0.))
        request['joints'].update({LEFT_FINGER:left, FINGER:right})
        xml = '<robot>' + ''.join(
            f'<joint name="{n}"><limit lower="{0 if "finger" in n else -3}" upper="{.044 if "finger" in n else 3}"/></joint>'
            for n in NAMES) + '</robot>'
        with patch('planner.Model'), patch.object(Planning, 'update'):
            return Planning(Mock(), request, xml=xml)

    def test_ros_samples_allow_bounded_right_elbow_correction_only_when_bracketed(self):
        from grasp_test import supported_ros_observation
        from active.recovery import _advanced, _stamps
        from active.prepare import SupportRecheck
        from route import JOINTS

        elbow = "openarm_right_joint4"
        xml = '<robot>' + ''.join(
            f'<joint name="{name}" type="{"prismatic" if name == FINGER else "revolute"}">'
            f'<limit lower="{0 if name in (elbow, FINGER) else -3}" upper="{.044 if name == FINGER else 3}"/></joint>'
            for name in JOINTS
        ) + '</robot>'
        names = (*JOINTS, LEFT_FINGER)

        def sample(nanosec, angle):
            return NS(name=names, position=[angle if name == elbow else 0. for name in names],
                      header=NS(stamp=NS(sec=2, nanosec=nanosec)))

        before = sample(10_000_000, -.001335)
        after = sample(30_000_000, -.001335)
        stamp = 2_020_000_000
        start = supported_ros_observation([before, after], stamp, xml)
        self.assertAlmostEqual(start["measured_joints"][elbow], -.001335)
        self.assertAlmostEqual(start["joints"][elbow], .01235)
        self.assertIs(start["support_recovery"]["motion_authority"], False)
        with self.assertRaisesRegex(ValueError, "around the chest exposure"):
            supported_ros_observation([before], stamp, xml)
        with self.assertRaises(SupportRecheck):
            supported_ros_observation([sample(10_000_000, .0001), after], stamp, xml)

        player = NS(node=NS(ros_only=True), last_stamp=2_010_000_000)
        previous = _stamps(player)
        self.assertFalse(_advanced(previous, _stamps(player)))
        player.last_stamp = 2_030_000_000
        self.assertTrue(_advanced(previous, _stamps(player)))

    def test_direct_correction_accepts_only_the_bounded_grasp_test_elbow_residual(self):
        from active.recovery import align
        from active.session import Active
        from route import JOINTS

        i = JOINTS.index("openarm_right_joint4")
        raw = (0.,) * i + (-.001335,) + (0.,) * (14 - i)
        req = dict(active=True, shelf_auto=True, stamp_ns=9_000_000_000,
                   support_recovery=dict(motion_authority=False, joints={
                       JOINTS[i]: dict(before_rad=raw[i], after_rad=raw[i]),
                   }))
        for grasp_test, final in ((False, raw[i]), (False, .01235),
                                  (True, raw[i]), (True, -.003)):
            clock = [10.]
            sent = [None]
            limits = [(-3., 3.)] * 15
            limits[i] = (0., 3.)
            right = Mock(side_effect=lambda msg: sent.__setitem__(0, msg.points[0].positions[3]))
            player = NS(node=NS(ros_only=True, direct_start=True, startup_pose=raw, limits=limits,
                                pump=lambda dt: clock.__setitem__(0, clock[0] + dt)),
                        startup_interlock=Mock(), lease=NS(lamp=None), scene_resumes=0,
                        arm={"left": Mock(), "right": NS(publish=right)}, command=raw)

            def monitor():
                player.last_stamp = round(clock[0] * 1e9)
                if sent[0] is not None:
                    return (*raw[:i], final, *raw[i+1:]), (0.,) * 15
                return raw, (0.,) * 15

            player.monitor = monitor
            planner = Mock()
            planner.request.return_value = dict(checked=8, motion_authority=False)
            with (
                patch("active.recovery.time.monotonic", side_effect=lambda: clock[0]),
                patch("active.recovery.time.time_ns", side_effect=lambda: round(clock[0] * 1e9)),
            ):
                request = dict(req, grasp_test=grasp_test)
                if final > 0 or (grasp_test and final == raw[i]):
                    axes = align(player, planner, request, ())
                    self.assertIn(JOINTS[i], axes)
                    trial = Active(NS(mock=False, limits=limits), player.command, [])
                    trial.grasp_test = grasp_test
                    trial.recovery_axes = axes
                    trial.planner = Mock()
                    trial.planner.request.return_value = {"state_checks": 8}
                    trial.player = player
                    trial.request("recheck_start", rest=trial.rest)
                    self.assertAlmostEqual(trial.planner.request.call_args.args[0]["q"][i], max(0., final))
                else:
                    with self.assertRaisesRegex(RuntimeError, "尚未抬臂"):
                        align(player, planner, request, ())
            right.assert_called_once()
            player.arm["left"].publish.assert_not_called()
            self.assertAlmostEqual(sent[0], .01235)

    def test_direct_supported_handoff_uses_the_checked_settled_pose(self):
        from active.recovery import _settle
        from route import JOINTS, RIGHT_ELBOW

        elbow = JOINTS.index(RIGHT_ELBOW)
        axes = [3, elbow]
        raw = list((0.,) * 15)
        raw[3] = raw[elbow] = -.0013
        target = raw[:14]
        target[3], target[elbow] = .005, .01235
        measured = raw.copy()
        measured[3] = measured[elbow] = .001
        limits = [(-3., 3.)] * 15
        limits[3] = limits[elbow] = (0., 3.)

        clock = [10.]
        node = NS(ros_only=True, direct_start=True, startup_pose=raw, limits=limits)
        player = NS(node=node, last_stamp=1, lease=NS(lamp=None), startup_interlock=Mock())
        def pump(dt):
            clock[0] += dt
            player.last_stamp += 1
        node.pump = pump
        player.monitor = lambda: (measured, (0.,) * 15)
        with patch("active.recovery.time.monotonic", side_effect=lambda: clock[0]):
            _settle(player, raw, target, axes, (1,), grasp_test=True)
            with self.assertRaisesRegex(RuntimeError, "尚未抬臂"):
                _settle(player, raw, target, axes, (player.last_stamp,), grasp_test=False)

    def test_closed_left_gripper_residual_keeps_raw_feedback_and_plans_without_moving_it(self):
        for raw in (-.0004650101, -.002, 0., .012):
            task = self.planning(raw)
            self.assertEqual(task.req['joints'][LEFT_FINGER], raw)
            state = task.state('right', np.zeros(7))
            self.assertEqual(state.joint_state.position[NAMES.index(LEFT_FINGER)], max(0.,raw))
            task.valid = lambda side,q,bag,finger: bool(task.state(side,q,bag,finger))
            points = np.zeros((2,15))
            points[:,-1] = .02
            self.assertEqual(validate(task,points,'return',None), {'checked':2})
            self.assertEqual(task.q[LEFT_FINGER], max(0.,raw))
            self.assertEqual(task.req['joints'][LEFT_FINGER], raw)

    def test_left_normalization_keeps_larger_nonfinite_right_and_route_bound_errors(self):
        for left, active, right in ((-.00201,True,.02), (float('nan'),True,.02),
                                    (-.000465,False,.02), (.045,True,.02), (0.,True,-.000465)):
            task = self.planning(left, active=active, right=right)
            with self.assertRaisesRegex(ValueError, 'V10 bounds'):
                task.state('right', np.zeros(7))

    def test_existing_capture_stages_candump_before_starting_its_reader(self):
        with patch.object(nuc, 'info', return_value={'Id':'lab', 'State':{'Running':True}, 'HostConfig':{'NetworkMode':'host'}}), \
                patch.object(nuc, 'owners', return_value=['openarm-dev']), \
                patch.object(nuc.subprocess, 'check_output', return_value='/tmp/one-bag-12345678'), \
                patch.object(nuc.subprocess, 'run') as command, \
                patch.object(nuc, 'snapshot'), patch.object(nuc, 'check_snapshot'), \
                patch.object(nuc, 'stage_candump') as stage, patch('builtins.open', mock_open()):
            nuc.capture(True, 2, chest_only=True, supported_start=True, shelf_depth=True)
        stage.assert_called_once_with('lab', '/tmp/one-bag-12345678')
        self.assertTrue(any('--existing-driver' in str(call.args) for call in command.call_args_list))
        with patch('host.shutil.which', return_value='/usr/bin/candump'), patch('host.subprocess.run') as copy:
            host.stage_candump('lab', '/tmp/one-bag-12345678')
        self.assertEqual(copy.call_args.args[0], ['docker','cp','/usr/bin/candump','lab:/tmp/one-bag-12345678/candump'])

    def test_direct_capture_cannot_fall_back_to_active_encoder_queries(self):
        with patch.dict(os.environ, OPENARM_DIRECT_START='1'), \
                patch.object(nuc, 'info', return_value={'Id':'lab', 'State':{'Running':True}, 'HostConfig':{'NetworkMode':'host'}}), \
                patch.object(nuc, 'owners', return_value=[]), \
                patch.object(nuc.subprocess, 'check_output') as stage, \
                patch.object(nuc.subprocess, 'run') as command:
            with self.assertRaisesRegex(RuntimeError, '已運行'):
                nuc.capture(True, 2, chest_only=True, supported_start=True)
        stage.assert_not_called()
        command.assert_not_called()

    def test_direct_host_keeps_existing_owner_and_never_starts_another_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'active-data').mkdir()
            import json
            request = dict(active=True, shelf_auto=True, shelf_stop=TRIAL, perception='temporal3d',
                           fixed_reference_matches=329, slots=[[.3,-.08,.21]], deck_cells=[[30,-8]],
                           stamp_ns=50_000_000, depth_stamp_ns=50_000_000, capture_sha256='this-run')
            plan = dict(capture_sha256='this-run', right_transfer=dict(carry_reference=dict(packet=1,knots=22,kept=22)))
            for name, data in (('request.json',request), ('plan.json',plan)):
                (root/'active-data'/name).write_text(json.dumps(data))
            (root/'active-data/hand-session').write_text('this-session')
            with patch.dict(os.environ, OPENARM_DIRECT_START='1', OPENARM_ROUTE='active', OPENARM_PAYLOAD='package',
                            OPENARM_VERIFY_LED='0', OPENARM_REQUIRE_HAND='1', OPENARM_SHELF_STOP='1',
                            OPENARM_SHELF_AUTO='1', OPENARM_ALLOW_LINK_RECOVERY='0'), \
                    patch.object(host, 'HERE', root), patch.object(host, 'claim_run'), patch.object(host, 'require_heartbeat'), \
                    patch.object(host, 'snapshot'), patch.object(host, 'select_container', return_value='lab'), \
                    patch.object(host, 'check_snapshot', return_value=[]), \
                    patch.object(host, 'owners', return_value=[]) as owners, \
                    patch.object(host, 'use_running_driver', return_value=0) as attach, \
                    patch.object(host, 'verify_startup_feedback') as query, patch.object(host, 'inside') as command:
                with self.assertRaisesRegex(RuntimeError, '已退出'):
                    host.run('run')
                attach.assert_not_called()
                owners.return_value = ['openarm-dev']
                self.assertEqual(host.run('run'), 0)
                attach.assert_called_once_with('lab', hand=True, shelf=True, auto=True)
                query.assert_not_called()
                command.assert_not_called()

    def test_direct_motion_skips_green_wait_and_still_confirms_the_live_hold(self):
        q = (0.,)*15
        node = Mock(mock=False, direct_start=True, startup_pose=q, active_control=Mock())
        node.active_control.run.return_value = 'observer_returned'
        node.get_subscriptions_info_by_topic.side_effect = lambda topic: [NS(node_name=topic.split('/')[1], node_namespace='/')]
        with patch('motion.Player') as factory, patch('motion.finish_at_rest', return_value=(q,0.)), \
                patch('motion.report'), patch.dict(os.environ, OPENARM_VERIFY_LED='1'):
            player = factory.return_value
            player.confirm_supported_start.return_value = q
            motion.execute(node, q, [], 'package', keep_driver=True)
            player.wait_for_lamp.assert_not_called()
            player.confirm_supported_start.assert_called_once_with(q)
            node.existing_hold.assert_called_once_with(q)
            with self.assertRaisesRegex(RuntimeError, 'retaining'):
                motion.execute(node, q, [], 'package', keep_driver=False)

    def test_direct_recovery_never_overrides_red_or_moving_feedback(self):
        q = (0.,)*15
        player = NS(node=NS(direct_start=True, startup_pose=q), lease=NS(lamp=None),
                    monitor=Mock(return_value=(q,q)), startup_interlock=Mock())
        self.assertEqual(_sample(player), (q,0.))
        player.lease.lamp = b'RED'
        with self.assertRaisesRegex(RuntimeError, 'confirmation'):
            _sample(player)
        player.lease.lamp = None
        player.monitor.return_value = (q, (.2,)+q[1:])
        with self.assertRaisesRegex(RuntimeError, 'moving'):
            _sample(player)

    def test_direct_heartbeat_still_sends_red_and_temporal_scene(self):
        source = Path(__file__).with_name('openarm-cod-test').read_text()
        function = source[source.index('    heartbeat() {'):source.index('    set +e\n', source.index('    heartbeat() {'))]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'active-data'
            folder.mkdir()
            (folder/'control-scene.json').write_text('{"stamp_ns":42}')
            script = 'verify=0; direct=1; metric=1; run=$DIRECT_TEST_RUN; still_requested() { return 0; };\n' + function + '\nheartbeat\n'
            result = subprocess.run(['bash','-ec',script], input='RED\n', text=True, capture_output=True,
                                    env=dict(os.environ, DIRECT_TEST_RUN=tmp), timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('RED\n', result.stdout)
        self.assertIn('TEMPORAL {"stamp_ns":42}\n', result.stdout)


if __name__ == '__main__':
    unittest.main()
