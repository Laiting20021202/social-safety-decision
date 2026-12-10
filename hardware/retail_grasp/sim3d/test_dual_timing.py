"""A paused physics clock must not hide sensor/transport/planner latency."""

import unittest

from active.metric import BASE
from active.temporal_control import scene_command
from sim3d.dual_bridge import observation_now


class TimingTests(unittest.TestCase):
    def test_wall_elapsed_expires_static_simulation_exposure(self):
        stamp = 1_000_000_000
        now = observation_now(
            {"exposure_monotonic_ns": 2_000_000_000},
            stamp,
            2_100_000_000,
            clock=lambda: 2_451_000_000,
        )
        self.assertEqual(now - stamp, 451_000_000)
        scene = {
            "stamp_ns": stamp,
            "frame": BASE,
            "capture_sha256": "a",
            "covered": False,
            "boxes_mm": [],
            "clear_count": 3,
        }
        with self.assertRaisesRegex(ValueError, "Stale"):
            scene_command(scene, "a", now)

    def test_legacy_replay_reports_lower_bound_instead_of_zero_age(self):
        self.assertEqual(observation_now({}, 10, 100, clock=lambda: 200), 110)

    def test_future_or_reversed_clock_is_rejected(self):
        for exposed, received, current in (
            (101, 100, 200),
            (1, 100, 99),
            (0, 100, 200),
        ):
            with self.assertRaises(ValueError):
                observation_now(
                    {"exposure_monotonic_ns": exposed},
                    10,
                    received,
                    clock=lambda value=current: value,
                )
