"""Operator-owned control stays running; acquisition never polls its CAN bus."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import host
import running_driver
import ros_domains
from route import FINGER, JOINTS, LEFT_FINGER
from single.capture import joint_sample


class ManualDriver(unittest.TestCase):
    def test_manual_launch_uses_the_deployed_plugin_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            process = Path(temp) / '101'
            parent = Path(temp) / '100'
            process.mkdir()
            parent.mkdir()
            (process / 'status').write_text('PPid:\t100\n')
            (process / 'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')
            (parent / 'cmdline').write_bytes(b'\0'.join(running_driver.LAUNCH + [b'arm_type:=v10', b'use_fake_hardware:=false']))
            with patch('running_driver.manual_plugin_identity', return_value='lab:diagnostic') as plugin:
                self.assertEqual(running_driver.verify_process(process, 4), 'lab:diagnostic')
                plugin.assert_called_once_with(process)
                with self.assertRaisesRegex(RuntimeError, 'domain'):
                    running_driver.verify_process(process, 0)
                (process / 'environ').write_bytes(b'PATH=/bin\0')
                self.assertEqual(ros_domains.process_domain(process), 0)
                self.assertEqual(running_driver.verify_process(process), 'lab:diagnostic')
                self.assertEqual(running_driver.verify_process(process, 0), 'lab:diagnostic')
                with self.assertRaisesRegex(RuntimeError, 'domain'):
                    running_driver.verify_process(process, 4)

    def test_active_attaches_to_the_existing_owner_without_starting_a_driver(self):
        with tempfile.TemporaryDirectory() as tmp, patch('host.HERE', Path(tmp)), \
                patch.dict(os.environ, OPENARM_ROUTE='active', OPENARM_VERIFY_LED='1',
                           OPENARM_REQUIRE_HAND='0', OPENARM_SHELF_STOP='0', OPENARM_SHELF_AUTO='0',
                           OPENARM_ALLOW_LINK_RECOVERY='0', OPENARM_PAYLOAD='package'), \
                patch('host.claim_run'), patch('host.require_heartbeat'), patch('host.snapshot'), \
                patch('host.select_container', return_value='lab-id'), \
                patch('host.check_snapshot', return_value=[]), \
                patch('host.owners', return_value=['openarm-dev']), \
                patch('host.inside') as command, \
                patch('host.use_running_driver', return_value=0) as attach, \
                patch('host.verify_startup_feedback') as poll:
            self.assertEqual(host.run('run'), 0)
            attach.assert_called_once_with('lab-id', hand=False, shelf=False, auto=False)
            poll.assert_not_called()
            self.assertFalse(any('ros2 launch' in c.args[2] for c in command.call_args_list))

    def test_supported_capture_uses_current_enabled_replies_without_refresh(self):
        rows = {n: (time.time(), .01 if n in (FINGER, LEFT_FINGER) else 0., 1, 0.)
                for n in (*JOINTS, LEFT_FINGER)}
        xml = '<robot>' + ''.join(
            f'<joint name="{n}" type="{"prismatic" if n == FINGER else "revolute"}">'
            '<limit lower="0" upper="2"/></joint>' for n in JOINTS
        ) + '</robot>'
        wire, alive = Mock(), Mock()
        wire.current.return_value = rows
        with patch('startup_feedback.probe_encoders') as query, \
                patch('single.capture.Path') as path:
            path.return_value.read_text.return_value = xml
            names, values = joint_sample(supported_start=True, wire=wire, check_driver=alive)
        self.assertEqual(len(names), 16)
        self.assertEqual(values.shape, (16, 2))
        alive.assert_called_once()
        wire.current.assert_called_once_with(enabled=True)
        query.assert_not_called()

    def test_active_finish_keeps_the_manual_driver(self):
        from motion import finish_at_rest
        node = Mock()
        rest = (0.,) * 14 + (.01,)
        node.state.return_value = 1, rest, (0.,) * 15
        with patch('motion.report'):
            actual, error = finish_at_rest(node, rest, keep_driver=True)
        self.assertEqual((actual, error), (rest, 0.))
        node.power_down_at_rest.assert_not_called()


if __name__ == '__main__':
    unittest.main()
