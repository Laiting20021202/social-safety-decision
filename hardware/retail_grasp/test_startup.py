import socket
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import host
from startup_feedback import BUS, FRAME, REPLY_MASK, read_encoders, require_supported_feedback


class StartupTests(unittest.TestCase):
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
        del replies[BUS['can1'][-1]]
        with self.assertRaisesRegex(RuntimeError, 'can1 缺少 0x18'):
            require_supported_feedback(replies)
        replies[BUS['can1'][-1]] = (time.time(), .025, 1, 0.)
        with self.assertRaisesRegex(RuntimeError, 'drive state'):
            require_supported_feedback(replies)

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

    def test_feedback_returns_before_native_startup(self):
        with patch('host.claim_run'), patch('host.require_heartbeat'), patch('host.preflight', return_value=[]), \
                patch('host.owners', return_value=[]), patch('host.verify_startup_feedback') as probe, \
                patch('host.ensure_container') as start:
            self.assertEqual(host.run('feedback'), 0)
            probe.assert_called_once()
            start.assert_not_called()

    def test_recovery_leaves_existing_owners_alone(self):
        with patch('host.snapshot'), patch('host.check_snapshot', return_value=['can0']), \
                patch('host.owners', return_value=['openarm-dev']), \
                patch('host.subprocess.run') as command, self.assertRaisesRegex(RuntimeError, 'openarm-dev'):
            host.recover_idle_links()
        command.assert_not_called()

    def test_down_and_warning_links_recover_once_with_their_own_configuration(self):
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
                patch('host.require_heartbeat'), patch.dict('os.environ', OPENARM_PROJECT_ID='local-image'), \
                patch('host.CONTAINER', 'laiting-openarm-test'), patch('host.subprocess.run') as command:
            host.recover_idle_links()
        right, left = [call.args[0] for call in command.call_args_list]
        self.assertEqual((right[-1], left[-1]), ('can0', 'can1'))
        self.assertIn('dbitrate 5000000', right[-3])
        self.assertNotIn('dbitrate', left[-3])
