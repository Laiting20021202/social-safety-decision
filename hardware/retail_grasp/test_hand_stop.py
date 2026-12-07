"""Exercise the native Player's actual send boundary without a ROS graph."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from active.hand_stop import SERIALS, Guard, HandStop, relay, validate
from motion import Player


class HandStopTests(unittest.TestCase):
    def setUp(self):
        self.run = "/tmp/openarm-hand-rgb-12345678"
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        swap = patch("active.hand_stop.state_path", return_value=self.path)
        swap.start()
        self.addCleanup(swap.stop)
        now = time.time_ns()
        self.row = {
            "run": self.run,
            "serials": SERIALS,
            "stamps": [now - 12345678, now],
            "veto": False,
        }
        self.guard = Guard(self.run)
        self.raw = [Mock(), Mock(), Mock()]
        node = SimpleNamespace(
            mock=True,
            hand_guard=self.guard,
            create_publisher=Mock(side_effect=self.raw),
        )
        self.player = Player(node, [0.0] * 15)

    def put(self, **updates):
        self.path.write_text(json.dumps({**self.row, **updates}))

    def test_each_view_stops_both_arms_and_gripper_even_after_green(self):
        for source in (
            "SAM3 wrist",
            "MediaPipe chest",
            "SAM3 chest",
            "MediaPipe wrist",
        ):
            self.guard = Guard(self.run)
            self.player.lease.hand_guard = self.guard
            for pub in (*self.player.arm.values(), self.player.finger):
                pub.guard = self.guard
            self.put()
            self.player.lease.check()
            for pub in (*self.player.arm.values(), self.player.finger):
                pub.publish("before")
            self.put(veto=source)
            with self.assertRaisesRegex(HandStop, source):
                self.player.arm["right"].publish("after")
            self.put()
            self.player.lease.lamp = b"GREEN"
            with self.assertRaises(HandStop):
                self.player.lease.check()
            for pub in (*self.player.arm.values(), self.player.finger):
                with self.assertRaises(HandStop):
                    pub.publish("after")
            for raw in self.raw:
                raw.publish.assert_called_once_with("before")
                raw.reset_mock()

    def test_missing_start_cannot_publish_first_command(self):
        for pub in (*self.player.arm.values(), self.player.finger):
            with self.assertRaises(HandStop):
                pub.publish("unsafe")
        for raw in self.raw:
            raw.publish.assert_not_called()

    def test_duplicate_input_and_source_closure_latch_at_relay(self):
        line = json.dumps(self.row)
        with self.assertRaisesRegex(HandStop, "Repeated"):
            relay(self.run, [line, line])
        with self.assertRaises(HandStop):
            self.guard.check()
        relay(self.run, [line])
        with self.assertRaisesRegex(HandStop, "closed"):
            Guard(self.run).check()

    def test_no_credit_for_skew_old_future_incomplete_or_cross_trial(self):
        t = self.row["stamps"][1]
        for updates in (
            {"run": "other"},
            {"serials": SERIALS[::-1]},
            {"veto": None},
            {"veto": 0},
            {"stamps": [t]},
            {"stamps": [t - 45_000_001, t]},
            {"stamps": [t + 1, t]},
            {"stamps": [t - 450_000_001] * 2},
        ):
            with self.assertRaises(HandStop):
                validate({**self.row, **updates}, self.run, t)

    def test_repeated_reads_expire_and_never_renew_operator(self):
        self.put()
        previous = self.player.lease.last
        self.player.lease.check()
        self.assertEqual(previous, self.player.lease.last)
        with (
            patch(
                "active.hand_stop.time.time_ns",
                return_value=self.row["stamps"][1] + 450_000_001,
            ),
            self.assertRaises(HandStop),
        ):
            self.player.lease.check()
