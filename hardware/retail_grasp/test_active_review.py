"""Classify archived trials without double counting workstation and NUC output."""

import json
import tempfile
import unittest
from pathlib import Path

from active.review import save, summarize


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.folder = self.run / "active-data"
        self.folder.mkdir()

    def test_stall_requires_a_changed_reference_and_unchanged_named_elbow(self):
        (self.run / "nuc-events.log").write_text(
            '{"event":"interrupted","stage":"supported_rest_recovery"}\n'
        )
        def replay(last, *, target=.01235, end=4.98):
            rows = [dict(stage="supported_rest_recovery", side="right", t=t,
                         names=["openarm_right_joint4", "openarm_right_joint1"],
                         q=[q, t], q_ref=[ref, 0.])
                    for t, q, ref in [(0., -.001335, -.001335), (2., -.001335, target),
                                      (end, last, target)]]
            (self.run / "tracking.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            return summarize(self.run)["stalled_elbow"]

        self.assertEqual(replay(-.001335), dict(samples=3, measured_rad=-.001335, reference_rad=.01235))
        self.assertIsNone(replay(-.000954))
        self.assertIsNone(replay(-.001335, target=-.001335))
        self.assertIsNone(replay(-.001335, end=1.))
        (self.run / "tracking.jsonl").write_text("not json")
        self.assertIsNone(summarize(self.run)["stalled_elbow"])

    def test_zero_crossing_on_taught_start_is_not_a_successful_elbow_correction(self):
        (self.run / "nuc-events.log").write_text('{"event":"supported_rest_recovered"}\n')
        stages = ["supported_rest_recovery"] * 2 + ["taught_start"] * 2
        (self.run / "tracking.jsonl").write_text("".join(
            json.dumps(dict(stage=stage, side="right", t=i*2., names=["openarm_right_joint4"],
                            q=[q], q_ref=[ref])) + "\n"
            for i, (stage, q, ref) in enumerate(zip(stages, [-.00248, -.002098, -.000191, .00248],
                                                    [-.00248, 0., .012226, .012338]))))
        result = summarize(self.run)
        response = result["right_elbow_recovery"]
        self.assertEqual(response["samples"], 2)
        self.assertEqual(response["peak_rad"], -.002098)
        self.assertEqual(response["first_in_range"]["stage"], "taught_start")
        self.assertIsNone(result["stalled_elbow"])

    def test_pre_drive_recheck_preserves_reason_without_a_controller_log(self):
        (self.run / "active-prepare.log").write_text("驅動未啟動。重測右肘 J4 仍在原位。\n")
        self.assertIn("右肘 J4", summarize(self.run)["reason"])

    def test_image_hold_recheck_does_not_imply_motion_or_completion(self):
        events = ["hand_route_hold", "hand_image_gap_hold", "hand_route_recheck",
                  "hand_route_hold", "hand_image_gap_hold", "interrupted"]
        (self.run / "nuc-events.log").write_text("".join(
            json.dumps(dict(event=event, time=i, phase="left_observe")) + "\n"
            for i, event in enumerate(events)))
        result = summarize(self.run)
        self.assertEqual(result["hand_route_holds"], [
            dict(phase="left_observe", time=0, recheck=2),
            dict(phase="left_observe", time=3)])
        self.assertEqual(result["hand_image_holds"], [
            dict(phase="left_observe", time=1, recheck=2),
            dict(phase="left_observe", time=4)])
        self.assertFalse(result["cycle_complete"] or result["observation_holds"])

    def test_logged_stops_preserve_stage_partial_cycle_and_individual_recoveries(self):
        events = [
            {"event": "package_contact"},
            {"event": "reached", "name": "lift"},
            {"event": "stage", "name": "carry_to_shelf", "time": 12.3},
            {"event": "active_plan", "op": "refine", "elapsed_ms": 731},
            *[
                {"event": "active_tracking_recovered", "trigger_mm": d}
                for d in [17.28, 16.30, 15.30]
            ],
            {"event": "interrupted", "stage": "bag1/carry_to_shelf", "time": 14.9},
        ]
        trace = (
            "".join(json.dumps(row) + "\n" for row in events)
            + "STOP: tracking compensation did not stabilize\n"
        )
        for file in ("events.log", "nuc-events.log"):
            (self.run / file).write_text(trace)
        save(self.run)
        result = json.loads((self.run / "active-review.json").read_text())
        self.assertEqual(result["source"], "nuc-events.log")
        self.assertEqual(result["reason"], "tracking compensation did not stabilize")
        self.assertEqual(result["stages"][0]["seconds"], 2.6)
        self.assertEqual(result["plans"][0]["elapsed_ms"], 731)
        self.assertTrue(result["package_contact"] and result["lift_reached"])
        self.assertEqual(len(result["tracking_repairs"]), 3)
        self.assertFalse(result["observation_holds"])
        self.assertFalse(result["gripper_open_verified"] or result["cycle_complete"])
        self.assertEqual((self.run / "events.log").read_text(), trace)

    def test_preflight_failures_and_no_data_never_become_success(self):
        self.assertIsNone(summarize(self.run)["reason"])
        (self.run / "active-prepare.log").write_text("ValueError: no path\n")
        self.assertIn("no path", summarize(self.run)["reason"])
        (self.folder / "plan.json").write_text(
            '{"right_transfer":{"final_descent":{"hold":["IK residual"]}}}'
        )
        self.assertIn("IK residual", summarize(self.run)["reason"])
        (self.folder / "capture.log").write_text("STARTUP_HOLD left J3\n")
        self.assertEqual(summarize(self.run)["reason"], "left J3")
        self.assertFalse(summarize(self.run)["cycle_complete"])

    def test_partial_log_and_obstruction_are_distinct_from_completion(self):
        f = self.run / "events.log"
        events = '{"event":"active_obstruction_hold","reason":"RGB change"}\n{"event":"active_hold_low_velocity","elapsed_ms":182}\n{"event":"cycle_complete","package_grasps":1,"shelf_releases":1,"returned_to_rest":true}\n'
        f.write_text(events + '{"event":"fin')
        result = summarize(self.run)
        self.assertEqual(result["malformed_records"], 1)
        self.assertFalse(result["cycle_complete"])
        self.assertEqual(result["observation_holds"][0]["low_velocity_ms"], 182)
        f.write_text(events + '{"event":"finished"}\n')
        self.assertTrue(summarize(self.run)["cycle_complete"])
