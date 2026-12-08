"""Offline scope and launch checks for the attended depth snapshot route."""

import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from active.shelf_stop import TRIAL, verify
from active.worker import route


class ShelfStop(unittest.TestCase):
    def test_requires_a_bound_current_depth_scan_and_packet_one(self):
        req = dict(active=True, shelf_stop=TRIAL, fixed_reference_matches=201,
                   slots=[[.30, -.08, .21]], deck_cells=[[30, -8]],
                   stamp_ns=50000000, depth_stamp_ns=50000001, capture_sha256="test")
        ref = dict(packet=1, knots=22, kept=22)
        plan = dict(capture_sha256="test", right_transfer=dict(carry_reference=ref))
        verify(req, plan)
        for change in (dict(rgb_only=True), dict(planning_only=True), dict(lift_only=True),
                       dict(depth_stamp_ns=1), dict(capture_sha256="stale"), dict(slots=[]),
                       dict(wrist_rgb={}), dict(fixed_reference_matches=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify({**req, **change}, plan)
        for change in (dict(packet=2), dict(kept=18), dict(knots=21)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(req, dict(plan, right_transfer=dict(carry_reference={**ref, **change})))
        with self.assertRaisesRegex(ValueError, "No hand detour"):
            route(SimpleNamespace(req=req), dict(op="hand_detour"))

    def test_launch_rejects_unattended_or_mixed_flags(self):
        cli = Path(__file__).resolve().with_name("openarm-cod-test")
        for flags in ([], ["--verify-led"], ["--hand-stop"], ["--verify-led", "--hand-stop"],
                      ["--verify-led", "--hand-stop", "--site-ready"]):
            result = subprocess.run([cli, "shelf-stop", *flags], stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=4)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b"READY", result.stdout)
