"""An invalid start may yield instructions, never a trajectory or a substituted start."""

import os
import pty
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from active.prepare import SupportRecheck, check_plan, check_repeated_stall
from single.planner import ARM, NAMES, Planning, pose, sequence


class SupportStartTests(unittest.TestCase):
    def setUp(self):
        task = self.task = Planning.__new__(Planning)
        task.req = {"active": True, "scene": {}}
        task.q = dict.fromkeys(NAMES, 0.0)
        task.limits = np.tile([-3.0, 3.0], (len(NAMES), 1))
        task.count = 1
        task.fk = lambda side, q, link: pose(
            np.eye(3), [0, 0.14 - 0.534 * q[1], 0.16 + 0.12 * q[3]]
        )
        task.update = Mock()
        task.valid = Mock(return_value=False)
        task.failure = "openarm_body_link0/wrist_camera"
        task.contact_depth_mm = 4.41
        task.check_state = Mock(return_value=True)
        task.observer_bypass = Mock(return_value=np.zeros((3, 7)))
        task.pickup = Mock()
        task.plan = Mock()

    def test_hint_never_substitutes_an_unmeasured_pose(self):
        task = self.task
        before = task.q.copy()
        task.check_state.side_effect = [False, True]
        result = sequence(task)
        view = result["left_view"]
        self.assertFalse(result["observation_after_lift_required"])
        self.assertNotIn("path", view)
        self.assertEqual(view["strategy"], "HOLD")
        hint = view["support_hint"]
        self.assertIs(hint["motion_authority"], False)
        self.assertAlmostEqual(hint["outward_mm"], 37.4)
        self.assertEqual(task.q, before)
        task.plan.assert_not_called()
        task.pickup.assert_not_called()
        task.observer_bypass.assert_called_once()
        task.update.assert_called_with(task.req["scene"])
        for state, dims in (
            (task.check_state.call_args.args[0], [0.22, 0.22, 0.18]),
            (task.state("left", np.zeros(7)), [0.20, 0.20, 0.16]),
        ):
            wrist = state.attached_collision_objects[0].object
            self.assertEqual(wrist.id, "wrist_camera")
            np.testing.assert_allclose(wrist.primitives[0].dimensions, dims)
        with self.assertRaisesRegex(SupportRecheck, "4.4 mm.*") as exc:
            check_plan(result)
        self.assertIn("機器人自己的左側", str(exc.exception))
        self.assertIn("3.7 公分", str(exc.exception))

    def test_other_or_multiple_contacts_do_not_offer_a_retry(self):
        for pair in (
            "wrist_camera/shelf",
            "openarm_body_link0/wrist_camera,a/b",
            "invalid state",
        ):
            self.task.failure = pair
            result = sequence(self.task)
            self.assertNotIn("support_hint", result["left_view"])
            with self.assertRaisesRegex(ValueError, "left_view") as error:
                check_plan(result)
            self.assertNotIsInstance(error.exception, SupportRecheck)
        self.task.check_state.assert_not_called()

    def test_no_hint_if_no_stationary_or_lift_candidate_passes(self):
        task = self.task
        task.check_state.return_value = False
        self.assertNotIn("support_hint", sequence(task)["left_view"])
        task.observer_bypass.assert_not_called()
        task.check_state.return_value = True
        task.observer_bypass.return_value = None
        self.assertNotIn("support_hint", sequence(task)["left_view"])
        task.update.assert_called_with(task.req["scene"])

    def test_both_arms_must_be_hanging_and_new_pose_within_limits(self):
        task = self.task
        for names in ARM.values():
            task.q[names[3]] = 0.3
            self.assertNotIn("support_hint", sequence(task)["left_view"])
            task.q[names[3]] = 0.0
        task.limits[NAMES.index(ARM["left"][1]), 0] = -0.01
        self.assertNotIn("support_hint", sequence(task)["left_view"])
        task.check_state.assert_not_called()

    def test_hint_requires_an_isolated_non_executable_hold(self):
        self.task.failure = "wrist_camera/openarm_body_link0"
        result = sequence(self.task)
        with self.assertRaises(SupportRecheck):
            check_plan(result)
        view = result["left_view"]
        for change in (
            {"motion_authority": True},
            {"outward_mm": 51},
            {"outward_mm": float("nan")},
        ):
            invalid = dict(view, support_hint={**view["support_hint"], **change})
            with self.assertRaisesRegex(ValueError, "left_view"):
                check_plan({"left_view": invalid})
        with self.assertRaisesRegex(ValueError, "left_view"):
            check_plan({"left_view": dict(view, path=[[0] * 7])})


class RecheckTerminalTests(unittest.TestCase):
    def invoke(self, answers, *, cancel=False, blocked=2, auto=False, elbow=False, direct=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        here = root / "hardware" / "retail_grasp"
        (here / "active").mkdir(parents=True)
        cli = here / "openarm-cod-test"
        shutil.copy(Path(__file__).with_name(cli.name), cli)
        shutil.copy(Path(__file__).parent / "active/review.py", here / "active")
        # No connection and no success exit. Stop at the last simulated scan.
        (root / "ssh").symlink_to("/bin/false")
        (here / "active" / "prepare.py").write_text("""
import os, sys
from pathlib import Path
p = Path(sys.argv[1])
p.mkdir()
n = len(list(p.parent.glob("blocked-start-*")))
(p / "marker").write_text(str(n))
if os.environ["AUTO_RETAKE"] == "1" and n == 0:
    (p / "retry-stationary").touch()
if os.environ["ELBOW_HOLD"] == "1":
    (p / "elbow-hold").touch()
if os.environ["CANCEL"] == "1":
    (Path(os.environ["XDG_STATE_HOME"]) / "openarm-cod-grasp-control/.stop-generation").write_text("stop")
sys.exit(75 if n < int(os.environ["BLOCKED"]) else 43)
""")
        env = dict(
            os.environ,
            XDG_STATE_HOME=str(root),
            OPENARM_RGB_MOUNT=str(here / "active" / "prepare.py"),  # CLI presence check only
            PATH=f"{root}:{os.environ['PATH']}",
            CANCEL=str(int(cancel)),
            BLOCKED=str(blocked),
            AUTO_RETAKE=str(int(auto)),
            ELBOW_HOLD=str(int(elbow)),
        )
        master, slave = pty.openpty()
        try:
            if not direct:
                os.write(master, ("READY\n" + answers).encode())
            arguments = ["shelf-auto", "--start"] if direct else ["run", "--route", "active", "--payload", "package", "--verify-led"]
            proc = subprocess.run(
                [str(cli), *arguments],
                check=False,
                stdin=slave,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                timeout=8,
            )
        finally:
            os.close(slave)
            os.close(master)
        markers = {
            f.parent.name: f.read_text()
            for f in (root / "openarm-cod-grasp").glob("*/*/marker")
        }
        run = next((root / "openarm-cod-grasp").iterdir())
        self.assertTrue((run / "active-prepare.log").is_file())
        self.assertTrue((run / "active-review.json").is_file(), proc.stdout)
        self.assertTrue((run / "active-source.partial").is_file())
        return proc, markers

    def test_direct_start_reaches_capture_without_any_terminal_answer(self):
        proc, markers = self.invoke('', blocked=0, direct=True)
        self.assertEqual(proc.returncode, 43, proc.stdout)
        self.assertEqual(markers, {'active-data': '0'})
        self.assertNotIn('輸入 READY', proc.stdout)
        self.assertNotIn('awaiting_lamp', proc.stdout)

    def test_direct_start_exits_instead_of_waiting_for_a_recheck_answer(self):
        proc, markers = self.invoke('', direct=True, auto=True)
        self.assertEqual(proc.returncode, 75, proc.stdout)
        self.assertEqual(markers, {'active-data': '0'})
        self.assertNotIn('輸入 RECHECK', proc.stdout)

    def test_missing_mount_exits_before_ready_and_encoder_access(self):
        cli = Path(__file__).with_name("openarm-cod-test")
        master, slave = pty.openpty()
        try:
            with tempfile.TemporaryDirectory() as state:
                proc = subprocess.run(
                    [cli, "run", "--route", "active", "--verify-led", "--hand-stop"],
                    env=dict(os.environ, OPENARM_RGB_MOUNT="", XDG_STATE_HOME=state),
                    stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    timeout=3, text=True,
                )
                self.assertEqual(proc.returncode, 2)
                self.assertIn("OPENARM_RGB_MOUNT", proc.stdout)
                self.assertNotIn("READY", proc.stdout)
                self.assertFalse(list(Path(state).iterdir()))
        finally:
            os.close(slave)
            os.close(master)

    def test_repeated_j4_stall_remeasures_once_before_drive_and_accepts_fresh_start(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "20261208-204246-previous"
            folder = root / "20261208-205000-current" / "active-data"
            folder.mkdir(parents=True)
            old.mkdir()
            (old / "native_started.json").touch()
            (old / "nuc-events.log").write_text(
                '{"event":"interrupted","stage":"supported_rest_recovery"}\n'
            )
            (old / "tracking.jsonl").write_text("".join(
                json.dumps(dict(stage="supported_rest_recovery", side="right", t=t,
                                names=["openarm_right_joint4"], q=[-.001335], q_ref=[ref])) + "\n"
                for t, ref in [(0, -.001335), (2, .01235), (4.98, .01235)]))
            # A camera-only failure does not replace the last driven trial.
            (root / "20261208-204900-camera").mkdir()
            pair = dict(before_rad=-.001335, after_rad=-.001335)
            req = dict(shelf_auto=True, support_recovery=dict(joints={"openarm_right_joint4": pair}))
            check_repeated_stall(folder, dict(req, shelf_auto=False))
            with self.assertRaises(SystemExit) as result:
                check_repeated_stall(folder, req)
            self.assertEqual(result.exception.code, os.EX_TEMPFAIL)
            self.assertTrue((folder / "retry-stationary").is_file())
            folder.rename(folder.parent / "blocked-start-auto")
            folder.mkdir()
            with self.assertRaisesRegex(SupportRecheck, r"\+0\.012350 rad，3 筆實測.*不重送"):
                check_repeated_stall(folder, req)
            self.assertTrue((folder / "elbow-hold").is_file())
            self.assertFalse((folder / "retry-stationary").exists())
            check_repeated_stall(folder, dict(shelf_auto=True, joints={"openarm_right_joint4": .01}))
            pair.update(before_rad=-.0021, after_rad=-.0021)
            check_repeated_stall(folder, req)

    def test_persistent_elbow_hold_does_not_prompt_repeated_retries(self):
        proc, markers = self.invoke("RECHECK\nREADY\nRED\n", elbow=True)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(len(markers), 2)
        self.assertEqual(proc.stdout.count("輸入 RECHECK"), 1)
        self.assertEqual(proc.stdout.count("等待右肘故障排查"), 2)
        self.assertIn("仍在等待", proc.stdout)

    def test_recheck_archives_every_blocked_scan_and_rescans(self):
        proc, markers = self.invoke("RECHECK\nRECHECK\n")
        self.assertEqual(proc.returncode, 43, proc.stdout)
        self.assertEqual(
            markers,
            {"blocked-start-1": "0", "blocked-start-2": "1", "active-data": "2"},
        )
        self.assertEqual(proc.stdout.count("輸入 RECHECK"), 2)

    def test_ready_at_recheck_keeps_the_same_run_and_never_confirms(self):
        proc, markers = self.invoke("RECHECK\nREADY\nRECHECK\n")
        self.assertEqual(proc.returncode, 43, proc.stdout)
        self.assertIn("READY 只用於開場", proc.stdout)
        self.assertEqual(markers, {"blocked-start-1": "0", "blocked-start-2": "1", "active-data": "2"})

    def test_red_resume_and_stop_all_never_refresh(self):
        for answer, cancel, code in (
            ("RED", False, 2),
            ("RESUME\nRED", False, 2),
            ("READY\nRED", False, 2),
            ("RECHECK", True, 1),
        ):
            proc, markers = self.invoke(answer + "\n", cancel=cancel)
            self.assertEqual(proc.returncode, code, proc.stdout)
            self.assertEqual(markers, {"active-data": "0"})

    def test_one_automatic_retake_without_manual_recheck(self):
        proc, markers = self.invoke("", blocked=1, auto=True)
        self.assertEqual(proc.returncode, 43, proc.stdout)
        self.assertEqual(markers, {"blocked-start-auto": "0", "active-data": "1"})
        self.assertNotIn("輸入 RECHECK", proc.stdout)

    def test_no_automatic_retake_on_cancel_or_pending_input(self):
        for answer, cancel, code in (("RED\n", False, 2), ("", True, 1)):
            proc, markers = self.invoke(answer, cancel=cancel, auto=True)
            self.assertEqual(proc.returncode, code, proc.stdout)
            self.assertEqual(markers, {"active-data": "0"})

    def test_ordinary_scan_failure_is_terminal(self):
        proc, markers = self.invoke("RECHECK\n", blocked=0)
        self.assertEqual(proc.returncode, 43, proc.stdout)
        self.assertNotIn("輸入 RECHECK", proc.stdout)
        self.assertEqual(markers, {"active-data": "0"})
