import fcntl
import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import host
from running_driver import LAUNCH, verify_process
from startup_feedback import BUS, FRAME, REPLY_MASK, read_encoders, require_supported_feedback


class StartupTests(unittest.TestCase):
    def test_adaptive_dependencies_checked_before_any_can_repair_or_driver(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, OPENARM_ROUTE='adaptive'))
            for name in ('claim_run', 'require_heartbeat', 'snapshot', 'select_container'):
                stack.enter_context(patch('host.' + name))
            stack.enter_context(patch('host.inside', return_value=subprocess.CompletedProcess([], 1)))
            repair = stack.enter_context(patch('host.recover_idle_links'))
            stage = stack.enter_context(patch('host.stage_files'))
            with self.assertRaisesRegex(RuntimeError, 'Python 依賴'):
                host.run('run')
            repair.assert_not_called()
            stage.assert_not_called()

    def test_only_refresh_frames_and_matching_disabled_replies(self):
        self.assertEqual(REPLY_MASK, 0xC00007FF)
        with ExitStack() as stack:
            channels = {}
            peers = []
            for bus in BUS:
                channel, peer = socket.socketpair(type=socket.SOCK_DGRAM)
                channels[stack.enter_context(channel)] = bus
                peers.append(stack.enter_context(peer))
                for number in range(1, 9):
                    payload = bytes((number, 128, 0, 128, 8, 0, 0, 0))
                    peer.send(FRAME.pack(0x10 + number, 8, 1, payload))
            replies = read_encoders(channels)
            for peer in peers:
                peer.settimeout(.1)
                for number in range(1, 9):
                    ident, size, flags, data = FRAME.unpack(peer.recv(FRAME.size))
                    self.assertEqual((ident, size, flags, data[:size]),
                                     (0x7FF, 8, 1, bytes((number, 0, 0xCC, 0, 0, 0, 0, 0))))
        require_supported_feedback(replies)
        finger = BUS['can0'][-1]
        with self.assertRaisesRegex(RuntimeError, '46.30 mm'):
            require_supported_feedback(dict(replies, **{finger: (time.time(), .046298, 0, 0.)}))
        del replies[BUS['can1'][-1]]
        with self.assertRaisesRegex(RuntimeError, 'can1 缺少 0x18'):
            require_supported_feedback(replies)
        replies[BUS['can1'][-1]] = (time.time(), .025, 1, 0.)
        with self.assertRaisesRegex(RuntimeError, 'drive state'):
            require_supported_feedback(replies)

    def test_check_can_overlap_run_but_active_operations_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp, patch('host.run', return_value=9) as operation:
            lock = Path(tmp, 'lock')

            def while_checking(mode):
                if mode == 'check':
                    return host.dispatch('run', lock)
                self.assertEqual(host.operation_holder(lock)[0], os.getpid())
                self.assertRaisesRegex(RuntimeError, '測試鎖使用中', host.dispatch, 'feedback', lock)
                return 9
            operation.side_effect = while_checking
            self.assertEqual(host.dispatch('check', lock), 9)
            operation.side_effect = None
            with lock.open('a') as old:
                fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(host.dispatch('check', lock), 9)
                for mode in ('run', 'feedback'):
                    with self.assertRaisesRegex(RuntimeError, '測試鎖使用中'):
                        host.dispatch(mode, lock)
            self.assertEqual(host.dispatch('feedback', lock), 9)

    def test_check_during_an_operation_only_reads_the_host(self):
        with patch('host.snapshot'), patch('host.check_snapshot', return_value=[]), patch('host.select_container'), \
                patch('host.owners', return_value=[host.CONTAINER]), patch('host.operation_holder', return_value=(54,'run')), \
                patch('host.use_running_driver') as client, patch('host.subprocess.run') as command:
            self.assertEqual(host.run('check'), 0)
            client.assert_not_called()
            command.assert_not_called()

    def test_either_payload_can_reuse_exactly_one_native_owner(self):
        with patch('host.claim_run'), patch('host.require_heartbeat'), patch('host.snapshot'), \
                patch('host.select_container', return_value='lab'), patch('host.check_snapshot', return_value=[]) as links, \
                patch('host.owners', return_value=[host.CONTAINER]) as owners, \
                patch('host.use_running_driver', return_value=7) as attach, patch('host.inside') as command, \
                patch('host.recover_idle_links') as recover, patch.dict(os.environ, OPENARM_PAYLOAD='empty'):
            for payload in ('empty', 'package'):
                with self.subTest(payload=payload):
                    os.environ['OPENARM_PAYLOAD'] = payload
                    owners.return_value = [host.CONTAINER]
                    self.assertEqual(host.run('run'), 7)
                    attach.assert_called_with('lab', check_only=False)
                    for conflicting in ([host.CONTAINER] * 2, ['other']):
                        owners.return_value = conflicting
                        with self.assertRaisesRegex(RuntimeError, '控制器使用'):
                            host.run('run')
            owners.return_value = [host.CONTAINER]
            links.return_value = ['can0']
            with self.assertRaisesRegex(RuntimeError, '無法在線復原'):
                host.run('run')
            self.assertEqual(attach.call_count, 2)
            command.assert_not_called()
            recover.assert_not_called()

    def test_only_a_native_process_in_the_physical_domain_can_be_borrowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, process = root/'10', root/'11'
            parent.mkdir()
            process.mkdir()
            lib = root/'driver.so'
            lib.touch()
            (parent/'cmdline').write_bytes(b'\x00'.join([b'python3', *LAUNCH, b'arm_type:=v10', b'use_fake_hardware:=false']))
            (process/'status').write_text('PPid: 10\n')
            (process/'environ').write_bytes(b'ROS_DOMAIN_ID=4\x00')
            (process/'maps').write_text('0-1 r-xp 0 1:2 3 ' + str(lib) + '\n')
            with patch('running_driver.LIBRARY', lib):
                verify_process(process, '4')
                with self.assertRaisesRegex(RuntimeError, 'domain'):
                    verify_process(process, '88')
                (process/'maps').write_text('')
                with self.assertRaisesRegex(RuntimeError, '外掛'):
                    verify_process(process, '4')
                (parent/'cmdline').write_bytes(b'other')
                with self.assertRaisesRegex(RuntimeError, 'launch'):
                    verify_process(process, '4')

    def test_warning_is_repairable_only_when_observable_and_quiet(self):
        link = {'parentbus': 'usb', 'flags': ['UP'], 'linkinfo': {'info_data': {
            'state': 'ERROR-WARNING', 'bittiming_const': {'name': 'pcan_usb_pro_fd'}}}}
        fault = {'interface': 'can0', 'level': 'fault', 'code': 'CAN_STATE', 'evidence': 'ERROR-WARNING'}
        findings = [fault]
        report = {'after': {'can0': {'link': link}}, 'containers': {'returncode': 0},
                  'processes': {'returncode': 0}, 'summary': {'findings': findings}}
        with self.assertRaisesRegex(RuntimeError, 'ERROR-WARNING'):
            host.check_snapshot(report, 'check')
        self.assertEqual(host.check_snapshot(report, 'before', idle=True, allow_repair=True), ['can0'])
        findings.append({'interface': 'can0', 'level': 'unknown', 'code': 'NO_RX_EVIDENCE',
                         'evidence': {'delta': {'rx_packets': 0, 'tx_packets': 1}}})
        with self.assertRaisesRegex(RuntimeError, 'traffic'):
            host.check_snapshot(report, 'before', idle=True, allow_repair=True)
        findings[-1] = dict(fault, code='EXISTING_SUBSCRIPTIONS', interface=None)
        with self.assertRaisesRegex(RuntimeError, 'EXISTING_SUBSCRIPTIONS'):
            host.check_snapshot(report, 'before', idle=True, allow_repair=True)

    def test_feedback_cli_skips_project_image_for_default_and_old_commands(self):
        launcher = Path(__file__).resolve().with_name('openarm-cod-test')
        with tempfile.TemporaryDirectory() as tmp:
            ssh = Path(tmp) / 'ssh'
            ssh.write_text('#!/bin/sh\ncat >/dev/null\necho reached-trial-staging >&2\nexit 31\n')
            ssh.chmod(0o700)
            docker = Path(tmp) / 'docker'
            docker.write_text('#!/bin/sh\necho unexpected-docker-call >&2\nexit 1\n')
            docker.chmod(0o700)
            env = dict(os.environ, PATH=tmp + ':' + os.environ['PATH'], XDG_STATE_HOME=tmp, OPENARM_BACKEND='project')
            for args in ([], ['--backend', 'project'], ['--backend', 'lab'], ['--backend', 'openarm-dev']):
                with self.subTest(args=args):
                    result = subprocess.run([str(launcher), 'feedback', *args], input='READY\n', text=True,
                                            capture_output=True, env=env, timeout=5)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('openarm-dev', result.stdout)
                    self.assertIn('reached-trial-staging', result.stderr)
                    self.assertNotIn('unexpected-docker-call', result.stderr)

    def test_selects_only_the_running_lab_container_even_with_legacy_environment(self):
        installation = {'Name': '/openarm-dev', 'Id': 'lab-instance', 'Image': 'lab-image',
                        'State': {'Running': True}, 'HostConfig': {'NetworkMode': 'host'}}
        with tempfile.TemporaryDirectory() as tmp, patch('host.HERE', Path(tmp)), \
                patch.dict('os.environ', OPENARM_BACKEND='project', OPENARM_PROJECT_ID='other-image'), \
                patch('host.info', return_value=installation) as inspect:
            self.assertEqual(host.select_container(), 'lab-instance')
            inspect.assert_called_once_with('openarm-dev')
            record = json.loads((Path(tmp) / 'native_container.json').read_text())
            self.assertEqual((record['Image'], record['ros_domain_id']), ('lab-image', 4))
            for running, network in ((False, 'host'), (True, 'bridge')):
                installation['State']['Running'] = running
                installation['HostConfig']['NetworkMode'] = network
                with self.assertRaisesRegex(RuntimeError, 'host'):
                    host.select_container()
            inspect.side_effect = subprocess.CalledProcessError(1, ['docker', 'inspect'])
            with self.assertRaisesRegex(RuntimeError, 'openarm-dev'):
                host.select_container()

    def test_feedback_returns_before_native_startup(self):
        with patch('host.claim_run'), patch('host.require_heartbeat'), patch('host.snapshot'), \
                patch('host.select_container', return_value='lab-id'), patch('host.check_snapshot', return_value=[]), \
                patch('host.owners', return_value=[]), patch('host.verify_startup_feedback') as probe, \
                patch('host.stage_files', return_value='/trial') as stage, patch('host.inside') as driver:
            self.assertEqual(host.run('feedback'), 0)
            stage.assert_called_once_with('lab-id', driver=False)
            probe.assert_called_once_with('lab-id', '/trial')
            driver.assert_not_called()

    def test_lab_probe_preserves_evidence_on_failure(self):
        reply = subprocess.CompletedProcess([], 1, stdout='{}', stderr='can1 缺少 0x18')
        report = {'after': {bus: {'link': {}} for bus in BUS}}
        with tempfile.TemporaryDirectory() as tmp, patch('host.HERE', Path(tmp)), \
                patch('host.snapshot', return_value=report) as snapshots, patch('host.check_snapshot'), \
                patch('host.require_heartbeat'), patch('host.owners', return_value=[]), \
                patch('host.subprocess.run', return_value=reply) as docker:
            with self.assertRaisesRegex(RuntimeError, 'can1 缺少 0x18'):
                host.verify_startup_feedback('lab-id', '/trial')
            self.assertEqual(docker.call_args.args[0], ['docker', 'exec', 'lab-id', 'bash', '-ec',
                             host.ENV + 'cd "$1"; exec python3 startup_feedback.py', 'bash', '/trial'])
            self.assertEqual(json.loads((Path(tmp) / 'startup_feedback.json').read_text()), {})
            self.assertEqual([c.args[0] for c in snapshots.call_args_list], ['before_feedback', 'after_feedback'])

    def test_run_cannot_launch_a_driver_after_failed_lab_probe(self):
        with patch('host.claim_run'), patch('host.require_heartbeat'), patch('host.snapshot'), \
                patch('host.select_container', return_value='lab-id'), patch('host.check_snapshot', return_value=[]), \
                patch('host.owners', return_value=[]), patch('host.stage_files', return_value='/trial'), \
                patch('host.inside') as commands, patch('host.verify_startup_feedback', side_effect=RuntimeError('0/8')):
            with self.assertRaisesRegex(RuntimeError, '0/8'):
                host.run('run')
            self.assertTrue(all(c.args[:2] == ('lab-id', '/trial') for c in commands.call_args_list))
            self.assertFalse(any('ros2 launch' in c.args[2] for c in commands.call_args_list))

    def test_recovery_leaves_existing_owners_alone(self):
        with patch('host.snapshot'), patch('host.check_snapshot', return_value=['can0']), \
                patch('host.owners', return_value=['openarm-dev']), \
                patch('host.subprocess.run') as command, self.assertRaisesRegex(RuntimeError, 'openarm-dev'):
            host.recover_idle_links('lab-id')
        command.assert_not_called()

    def test_faulty_links_reapply_both_rates_even_when_the_cached_timing_matches(self):
        def report(states):
            findings = []
            links = {}
            for bus, state in zip(BUS, states):
                data = {'state': state, 'bittiming_const': {'name': 'pcan_usb_pro_fd'}}
                flags = []
                if state == 'STOPPED':
                    findings.append({'code': 'BITRATE_UNVERIFIED', 'evidence': None, 'level': 'unknown', 'interface': bus})
                else:
                    flags = ['UP']
                    data.update(bittiming={'bitrate': 1000000}, data_bittiming={'bitrate': 5000000}, ctrlmode=['FD'])
                if state != 'ERROR-ACTIVE':
                    findings.append({'code': 'CAN_STATE', 'evidence': state, 'level': 'fault', 'interface': bus})
                links[bus] = {'link': {'parentbus': 'usb', 'flags': flags, 'linkinfo': {'info_data': data}}}
            return {'after': links, 'summary': {'findings': findings}, 'processes': {'returncode': 0},
                    'containers': {'returncode': 0}}

        before = report(('STOPPED', 'ERROR-PASSIVE'))
        after = report(('ERROR-ACTIVE', 'ERROR-ACTIVE'))
        with patch('host.snapshot', side_effect=[before, after]), patch('host.owners', return_value=[]), \
                patch('host.require_heartbeat'), patch('host.subprocess.run') as command:
            host.recover_idle_links('lab-id')
        right, left = [call.args[0] for call in command.call_args_list]
        self.assertEqual(right[:4], ['docker', 'exec', 'lab-id', '/bin/sh'])
        self.assertEqual(left[:4], right[:4])
        self.assertEqual((right[-1], left[-1]), ('can0', 'can1'))
        self.assertIn('dbitrate 5000000', right[-3])
        self.assertEqual(right[-3], left[-3])
        self.assertLess(left[-3].index('down'), left[-3].index('bitrate 1000000'))
        self.assertLess(left[-3].index('fd on'), left[-3].index(' up'))
