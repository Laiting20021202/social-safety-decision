import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from native import Native, StaleJointFeedback
from route import JOINTS, LEFT_FINGER


class StartupFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.node = Mock(stage='startup', startup_pose=None, check_driver=None, fixture_width=None, wire=None)
        self.node._read_state = lambda: Native._read_state(self.node)
        self.node.get_clock.return_value.now.side_effect = lambda: SimpleNamespace(nanoseconds=round(self.now*1e9))
        self.joints(self.now - .945)
        self.node.pump.side_effect = self.advance

    def joints(self, stamp):
        sec, ns = divmod(round(stamp*1e9), 10**9)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=ns))
        names = (*JOINTS, LEFT_FINGER)
        self.node.last = self.now, SimpleNamespace(header=header, name=names, position=[0.]*16, velocity=[0.]*16)

    def advance(self, dt):
        self.now += dt

    def read(self):
        with patch('native.time.monotonic', side_effect=lambda: self.now), patch('native.report'):
            return Native.state(self.node)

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

    def test_motion_stale_source_or_delivery_stops_without_wait(self):
        self.node.stage = 'bag1/carry_to_shelf'
        with self.assertRaisesRegex(StaleJointFeedback, 'source 0.945'):
            self.read()
        self.joints(self.now)
        self.node.last = (self.now-.9, self.node.last[1])
        with self.assertRaisesRegex(StaleJointFeedback, 'received 0.900'):
            self.read()
        self.node.pump.assert_not_called()
