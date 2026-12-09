"""Exercise the supported scan and handover without sending any CAN frames."""

import json
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import numpy as np

from active.prepare import station, supported_observation
from active.session import Active, require_start
from route import (
    ACTIVE_CORRECTION_TRAVEL,
    ACTIVE_MAX_OFFSET,
    FINGER,
    JOINTS,
    LEFT_FINGER,
    REST_LIMIT_MARGIN,
    joint_limits,
)
from single import capture
from wire import BUS

NAMES = [name for group in BUS.values() for name in group]
J3 = "openarm_left_joint3"
HI = 1.570796
STAMP = 1_050_000_000


def model():
    root = ElementTree.Element("robot")
    for name in NAMES:
        finger = name in (FINGER, LEFT_FINGER)
        j = ElementTree.SubElement(
            root, "joint", name=name, type="prismatic" if finger else "revolute"
        )
        lo, hi = (0, 0.044) if finger else (-HI, HI)
        ElementTree.SubElement(j, "limit", lower=str(lo), upper=str(hi))
    return ElementTree.tostring(root, encoding="unicode")


XML = model()


def scan(a, b):
    readings = {"names": np.array(NAMES)}
    for label, t, x in (("before", 1e9, a), ("after", 1.1e9, b)):
        readings[label] = np.array([[t, 0.02 if "finger" in n else 0.0] for n in NAMES])
        readings[label][NAMES.index(J3), 1] = x
    return readings


class CameraDiscoveryTests(unittest.TestCase):
    rgb = ("camera1", capture.RGB)
    info = ("camera1", capture.INFO)
    valid = SimpleNamespace(node_namespace="/camera", node_name="camera1", endpoint_gid=[1])
    unknown = SimpleNamespace(node_namespace="_NODE_NAMESPACE_UNKNOWN_",
                              node_name="_NODE_NAME_UNKNOWN_", endpoint_gid=[1])

    def test_waits_for_absent_then_unresolved_publisher_only_during_discovery(self):
        node, spin = Mock(), Mock()
        node.get_publishers_info_by_topic.side_effect = [[], [self.unknown], [self.valid]]
        ids = capture.wait_for_owners(node, [self.rgb], spin)
        self.assertEqual(ids, {self.rgb: bytes([1])})
        self.assertEqual(spin.call_count, 2)
        for keys in ([], [self.unknown]):
            node.get_publishers_info_by_topic.side_effect = [keys]
            with self.assertRaises(RuntimeError):
                capture.check_owner(node, *self.rgb)

    def test_missing_source_timeout_names_the_unresolved_topic(self):
        node = Mock()
        node.get_publishers_info_by_topic.side_effect = [[self.valid], [self.unknown]]
        with self.assertRaisesRegex(TimeoutError, "/camera/camera1/color/camera_info") as exc:
            capture.wait_for_owners(node, [self.rgb, self.info], Mock(side_effect=TimeoutError))
        self.assertNotIn(capture.RGB, str(exc.exception))

    def test_never_waits_out_wrong_duplicate_or_invalid_publishers(self):
        other = SimpleNamespace(node_namespace="/camera", node_name="fixed_left", endpoint_gid=[2])
        blank = SimpleNamespace(node_namespace="/camera", node_name="camera1", endpoint_gid=[0])
        for keys in ([other], [self.valid, self.unknown], [blank]):
            node, spin = Mock(), Mock()
            node.get_publishers_info_by_topic.return_value = keys
            with self.assertRaisesRegex(RuntimeError, "/camera/camera1/color/image_raw/compressed"):
                capture.wait_for_owners(node, [self.rgb], spin)
            spin.assert_not_called()

    def test_bound_endpoint_cannot_disappear_or_change_while_waiting_for_another(self):
        changed = SimpleNamespace(node_namespace="/camera", node_name="camera1", endpoint_gid=[2])
        for replacement in ([], [self.unknown], [changed]):
            node, spin = Mock(), Mock()
            node.get_publishers_info_by_topic.side_effect = [[self.valid], [], replacement]
            with self.assertRaises(RuntimeError):
                capture.wait_for_owners(node, [self.rgb, self.info], spin)
            spin.assert_called_once()


class ActiveEncoderTests(unittest.TestCase):
    def setUp(self):
        self.log = StringIO()
        self.rows = {
            n: (time.time(), 0.02 if "finger" in n else 0.0, 0, None) for n in NAMES
        }
        self.rows[J3] = (time.time(), HI + 0.006, 0, None)

    def sample(self, supported=True):
        with (
            patch("startup_feedback.probe_encoders", return_value=self.rows),
            patch.object(Path, "read_text", return_value=XML),
            patch.object(
                ElementTree,
                "parse",
                return_value=ElementTree.ElementTree(ElementTree.fromstring(XML)),
            ),
            redirect_stderr(self.log),
        ):
            return capture.joint_sample(supported_start=supported)

    def test_active_preserves_the_raw_angle_and_survey_keeps_its_gate(self):
        names, data = self.sample()
        self.assertEqual(data[names.index(J3), 1], HI + 0.006)
        self.assertEqual(
            json.loads(self.log.getvalue().removeprefix("ENCODER_SAMPLE "))[J3][1],
            HI + 0.006,
        )
        with self.assertRaisesRegex(ValueError, J3):
            self.sample(False)

    def test_first_rejected_value_survives_without_an_npz(self):
        self.rows[J3] = (time.time(), 1.59, 0, None)
        with self.assertRaisesRegex(
            SystemExit, "STARTUP_HOLD .*joint3.*1.590000.*1.570796.*自動向內校正"
        ):
            self.sample()
        self.assertIn(J3, self.log.getvalue())

    def test_stale_missing_enabled_unsupported_or_invalid_gripper_holds(self):
        t = time.time()
        for name, row in [
            (J3, None),
            (J3, (t - 1, 0, 0, None)),
            (J3, (t, 0, 1, None)),
            (JOINTS[0], (t, 0.201, 0, None)),
            (LEFT_FINGER, (t, 0.0461, 0, None)),
            (FINGER, (t, -0.0021, 0, None)),
        ]:
            with self.subTest(name=name, row=row), patch.dict(self.rows):
                if row is None:
                    del self.rows[name]
                else:
                    self.rows[name] = row
                with self.assertRaisesRegex(SystemExit, "STARTUP_HOLD"):
                    self.sample()

    def test_both_sides_of_the_old_and_new_boundary_keep_measured_geometry(self):
        for sign in (-1, 1):
            for delta in (
                0.00249,
                0.00251,
                0.006,
                0.00872,
                REST_LIMIT_MARGIN,
                0.01251826,
                ACTIVE_MAX_OFFSET,
            ):
                with self.subTest(sign=sign, delta=delta):
                    x = sign * (HI + delta)
                    data = scan(x, x)
                    req = supported_observation(data, STAMP, XML)
                    self.assertLess(abs(req["joints"][J3]), HI)
                    self.assertLessEqual(
                        abs(req["joints"][J3] - x), ACTIVE_CORRECTION_TRAVEL + 1e-12
                    )
                    self.assertEqual(req["measured_joints"][J3], x)
                    self.assertEqual(
                        req["support_recovery"]["joints"][J3]["before_rad"], x
                    )
                    self.assertFalse(req["support_recovery"]["motion_authority"])
                    self.assertEqual(data["before"][NAMES.index(J3), 1], x)
                    self.assertEqual(req["joints"][FINGER], 0.02)
            x = sign * (HI + ACTIVE_MAX_OFFSET + 1e-6)
            for pair in [
                (x, sign * (HI + ACTIVE_MAX_OFFSET - 0.0001)),
                (sign * (HI + ACTIVE_MAX_OFFSET - 0.0001), x),
            ]:
                with self.assertRaisesRegex(ValueError, J3):
                    supported_observation(scan(*pair), STAMP, XML)

    def test_one_outside_sample_requires_replanning_even_if_exposure_is_legal(self):
        req = supported_observation(scan(HI + 0.0005, HI - 0.0015), STAMP, XML)
        self.assertAlmostEqual(req["joints"][J3], HI - 0.0005)
        rest = tuple(req["joints"][k] for k in JOINTS)
        self.assertTrue(require_start(dict(req, stamp_ns=STAMP), rest, STAMP + 1))
        nominal = supported_observation(scan(HI, HI), STAMP, XML)
        self.assertEqual(set(nominal), {"joints"})
        self.assertFalse(require_start(dict(nominal, stamp_ns=STAMP), rest, STAMP + 1))

    def test_handover_delta_uses_raw_exposure_not_preview(self):
        req = supported_observation(scan(HI + 0.006, HI + 0.006), STAMP, XML)
        rest = dict(req["joints"], openarm_left_joint3=HI - 0.021)
        with self.assertRaisesRegex(RuntimeError, "support pose changed"):
            require_start(
                dict(req, stamp_ns=STAMP), tuple(rest[k] for k in JOINTS), STAMP + 1
            )

    def test_unstable_unsupported_nonfinite_and_late_pairs_cannot_recover(self):
        for name, x in [
            (J3, HI + 0.002),
            (JOINTS[4], 0.00251),
            (JOINTS[1], float("nan")),
        ]:
            d = scan(HI + 0.006, HI + 0.006)
            d["after"][NAMES.index(name), 1] = x
            with self.assertRaises(ValueError):
                supported_observation(d, STAMP, XML)
        d = scan(HI + 0.006, HI + 0.006)
        for key in ("before", "after"):
            d[key][NAMES.index(JOINTS[0]), 1] = 0.201
        with self.assertRaisesRegex(ValueError, "支撐垂姿"):
            supported_observation(d, STAMP, XML)
        with self.assertRaisesRegex(ValueError, "bracket"):
            supported_observation(
                scan(HI + 0.006, HI + 0.006), STAMP + 200_000_000, XML
            )

    def test_no_planner_submission_until_recovered_axis_really_in_range(self):
        node = SimpleNamespace(mock=False, limits=joint_limits(XML))
        trial = Active(node, (0.0,) * 15, [])
        trial.recovery_axes = (J3,)
        trial.planner = Mock()
        trial.planner.request.return_value = {"state_checks": 5}
        q = [0.0] * 15
        trial.player = SimpleNamespace(scene_resumes=0, monitor=lambda: (q, None))
        for x in (HI + 0.0001, -HI - 0.0001, float("nan")):
            q[JOINTS.index(J3)] = x
            with self.assertRaisesRegex(ValueError, J3):
                trial.request("recheck_start", rest=trial.rest)
        trial.planner.request.assert_not_called()
        q[JOINTS.index(J3)] = HI - 0.0001
        with patch("active.session.report"):
            trial.request("recheck_start", rest=trial.rest)
        self.assertEqual(trial.planner.request.call_args.args[0]["q"], q)

    def test_station_preserves_remote_failure_and_only_reports_cause(self):
        error = "ENCODER_SAMPLE {}\nSTARTUP_HOLD openarm_left_joint3 1.59 rad\nTraceback ...\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in (
                ".agents/skills/openarm-can-diagnostics/scripts/can_preflight.py",
                "hardware/hand_guided/chest_depth.py",
                "hardware/hand_guided/camera_domains.py",
                "hardware/hand_guided/temporal_input.py",
                "rgb_check.py",
                "capture.py",
                "nuc.py",
                "host.py",
                "ros-domain-id",
                "wire.py",
                "route.py",
                "shelf-route.json",
                "startup_feedback.py",
                "running_driver.py",
                "ros_domains.py",
                "supported_stop.py",
            ):
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).touch()
            with (
                patch.multiple(station, ROOT=root, HERE=root, RETAIL=root),
                patch.object(
                    station.subprocess,
                    "check_output",
                    return_value="/tmp/pouch-scan-12345678",
                ),
                patch.object(
                    station.subprocess,
                    "run",
                    side_effect=[CompletedProcess([], 1, stderr=error.encode())]
                    + [CompletedProcess([], 0)] * 3,
                ) as run,
                redirect_stdout(StringIO()),
            ):
                with self.assertRaisesRegex(
                    ValueError, "^openarm_left_joint3 1.59 rad .*capture.log"
                ) as exc:
                    station.acquire(
                        root, True, 2.0, chest_only=True, supported_start=True
                    )
                self.assertNotIn("Traceback", str(exc.exception))
                self.assertIn("nuc.py active 2.0", run.call_args_list[0].args[0][-1])
                self.assertEqual((root / "capture.log").read_text(), error)
                self.assertFalse((root / "data.npz").exists())

    def test_no_supported_start_outside_attended_chest_scan(self):
        with patch.object(station.subprocess, "check_output") as ssh:
            for args in ({}, {"chest_only": True, "baseline": True}):
                with self.assertRaises(ValueError):
                    station.acquire(None, True, 2.0, supported_start=True, **args)
            with self.assertRaises(ValueError):
                station.acquire(None, False, 2.0, chest_only=True, supported_start=True)
            ssh.assert_not_called()

    def test_replan_before_lift_for_either_scan_or_driver_correction(self):
        for scan_offset, native_offset in ((0.006, 0.0), (0.0, 0.006), (0.0, 0.0)):
            with (
                self.subTest(scan=scan_offset, native=native_offset),
                tempfile.TemporaryDirectory() as tmp,
            ):
                x = HI + scan_offset
                req = supported_observation(scan(x, x), STAMP, XML)
                req.update(stamp_ns=time.time_ns(), capture_sha256="test")
                rest = tuple(req["joints"][k] for k in JOINTS)
                raw = list(rest)
                raw[JOINTS.index(J3)] += native_offset
                node = SimpleNamespace(
                    mock=False,
                    limits=joint_limits(XML),
                    packet_frames={1: {}},
                    startup_pose=raw,
                    pump=lambda dt: None,
                )
                trial = Active(node, rest, [])
                trial.folder = Path(tmp)
                (trial.folder / "request.json").write_text(json.dumps(req))
                live = list(rest)
                live[JOINTS.index(J3)] -= 0.0003
                player = SimpleNamespace(
                    scene_resumes=0,
                    monitor=Mock(return_value=(live, None)),
                    recovery_axes=(J3,) if native_offset else (),
                )
                trial.move, trial.observe_then_pick = Mock(), Mock()
                with (
                    patch("active.vision.Cameras"),
                    patch("active.session.planning") as plan,
                    patch("active.session.align", return_value=()),
                    patch("active.session.report"),
                ):
                    send = plan.return_value.__enter__.return_value.request
                    send.return_value = {
                        "state_checks": 5,
                        "path": [live[:7], live[:7]],
                        "hand_lift_m": 0.1,
                    }
                    self.assertTrue(trial.run(player))
                send.assert_called_once()
                submitted = send.call_args.args[0]
                self.assertEqual(
                    submitted["op"],
                    "recheck_start" if scan_offset or native_offset else "view",
                )
                self.assertEqual(submitted["q"], live)
                trial.move.assert_called_once()
