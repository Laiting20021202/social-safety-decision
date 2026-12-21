"""Offline regression tests. The robot model and recording tests use local assets only."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
from evaluate import MODEL_SHA, evaluate
from plan import Robot, build, check_motion, curve, recording, sha
from scipy.spatial.transform import Rotation
from verify import read_trace

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/cod_seven"
SEVEN = Path(os.environ.get("SEVEN", Path.home() / "Desktop/laiting/seven_step"))
STATE = Path.home() / ".local/state/laiting-seven"


def report(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


class Evidence(unittest.TestCase):
    def test_original_model_and_contact_script(self):
        for name, digest in MODEL_SHA.items():
            self.assertEqual(sha(HERE.parent / "three_bag_imitation" / name), digest)
        self.assertEqual(
            sha(HERE / "isaac_contact.py"),
            report("nominal")["model"]["simulation_sha256"],
        )

    def test_contact_and_motion_are_paired(self):
        p = report("nominal")
        m = report("motion")
        self.assertTrue(p["passed"] and m["passed"])
        self.assertEqual(m["packet_bands"], 7)
        for key in ("input_sha256", "trace_sha256"):
            self.assertEqual(p[key], m[key])
        self.assertFalse(p["motion_authorized"] or m["motion_authorized"])
        self.assertLess(p["max_adjacent_bend_deg"], 5.0)
        self.assertLess(abs(p["final_center_yaw_deg"]), 2.0)
        self.assertAlmostEqual(p["final_bottom_m"], 0.339, places=5)
        self.assertGreater(p["pre_release_bottom_gap_m"], 0.02)
        self.assertEqual(p["pad_fixture_contact_ticks"], 0)

    def test_material_failures_are_reported(self):
        for seed in (231, 232, 839110):
            p = report(f"seed-{seed}")
            self.assertFalse(p["passed"])
            self.assertFalse(all(p["checks"].values()))
            self.assertEqual(p["model"]["seed"], seed)
            self.assertEqual(p["input_sha256"], report("nominal")["input_sha256"])

    def test_trace_identity_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(b"{}", {"metadata": np.array('{"input_sha256":"other"}')})


@unittest.skipUnless(
    (SEVEN / "site/native.urdf").exists() and (STATE / "monitor.log").exists(),
    "local seven-step model and recording required",
)
class RecordedPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = Robot(SEVEN)
        cls.routes = recording(SEVEN, STATE)
        cls.plan = build(cls.robot, cls.routes)

    def test_unmodified_face_and_side_grasp(self):
        plan = self.plan
        self.assertNotIn("seam", plan)
        self.assertFalse(plan["motion_authorized"])
        p = Rotation.from_matrix(plan["pouch_rot"])
        np.testing.assert_allclose(p.apply([0, 1, 0]), [0, 1, 0], atol=1e-7)
        np.testing.assert_allclose(plan["grip_point"], [0, -0.036, 0.030])
        a = plan["segments"][0]
        pos, rot = self.robot.pose(curve(a["knots"])(a["duration"]))
        np.testing.assert_allclose(
            pos + rot.apply(plan["pad_center_tcp"]),
            plan["pouch_center"] + p.apply(plan["grip_point"]),
            atol=1e-6,
        )
        self.assertAlmostEqual(abs(rot.apply([0, 1, 0]) @ p.apply([1, 0, 0])), 1.0)
        self.assertAlmostEqual(
            (np.array(plan["pouch_center"]) + p.apply([0, 0, -0.084]))[2], 0.2705
        )

    def test_joins_and_arm_bounds(self):
        q0 = self.routes["OUT"]["trajectory"]["knots"][0][1:8]
        prev = q0
        for s in self.plan["segments"]:
            np.testing.assert_allclose(s["left"], self.routes["OUT"]["q16"][:7])
            k = np.asarray(s["knots"])
            self.assertLessEqual(check_motion(k)[0], 1.000001)
            np.testing.assert_allclose(k[0, 1:8], prev, atol=1e-8)
            self.assertTrue((np.diff(k[:, 0]) > 0).all())
            self.assertTrue(
                (self.robot.lo < k[:, 1:8]).all() and (self.robot.hi > k[:, 1:8]).all()
            )
            prev = k[-1, 1:8]
        np.testing.assert_allclose(prev, q0, atol=1e-8)

    def test_fixed_shelf_and_slot(self):
        boxes = {o["name"]: o for o in self.plan["obstacles"]}

        def edge(name, sign):
            return np.array(boxes[name]["center"]) + sign * 0.5 * np.array(
                boxes[name]["size"]
            )

        self.assertAlmostEqual(edge("shelf", -1)[0], 0.427)
        self.assertAlmostEqual(edge("shelf", 1)[2], 0.339)
        self.assertAlmostEqual(
            edge("rear_stop", -1)[0] - edge("front_stop", 1)[0], 0.020
        )
        self.assertLess(edge("front_stop", 1)[2] - 0.339, 0.074)
        self.assertEqual(len(boxes), 8)

    @unittest.skipUnless(
        os.environ.get("SOFT_TRACE"), "use SOFT_TRACE with a matching local archive"
    )
    def test_saved_trace(self):
        p = Path(os.environ["SOFT_TRACE"])
        read_trace(p, self.plan, report("nominal")["input_sha256"])
        with self.assertRaises(ValueError):
            read_trace(p, self.plan, "stale")
        with np.load(p, allow_pickle=False) as d:
            x = dict(d)
        raw = json.dumps(self.plan, allow_nan=False).encode()
        self.assertTrue(evaluate(raw, x)["passed"])
        x["pad_fixture"][0, 0, 0] = 1.0
        self.assertFalse(evaluate(raw, x)["checks"]["pads_clear"])


if __name__ == "__main__":
    unittest.main()
