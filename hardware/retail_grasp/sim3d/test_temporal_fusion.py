import unittest

import numpy as np
from active.metric import BASE, shadow_boxes
from active.temporal_control import evaluate, scene_command
from sim3d.stereo import calibration_sha
from sim3d.temporal_fusion import envelope
from sim3d.temporal_pair import HEAD_SHA, ORIGIN, SHAPE, VOXEL_M, joint_packet


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(16)
        self.views = [
            {
                "camera_id": n,
                "stamp_ns": 1000,
                "rgb_sha256": "a" * 64,
                "K": np.eye(3),
                "base_from_optical": np.eye(4),
            }
            for n in ("chest", "wrist")
        ]
        self.classes = np.zeros(SHAPE, np.uint8)
        self.result = {
            "processed": True,
            "clearance_claim": False,
            "classes": self.classes,
            "q_sha256": joint_packet(self.q)["q_sha256"],
            "views": [
                {
                    **{k: v[k] for k in ("camera_id", "stamp_ns", "rgb_sha256")},
                    "calibration_sha256": calibration_sha(
                        v["K"], v["base_from_optical"]
                    ),
                }
                for v in self.views
            ],
            "model": {
                "head_sha256": HEAD_SHA,
                "origin_m": list(ORIGIN),
                "shape": list(SHAPE),
                "voxel_m": VOXEL_M,
            },
            "sequence": {"memory_reused": True},
            "metric_scale": {"scale": 1.0, "valid_points": 100, "fallback": False},
        }
        # A measurement near a voxel's upper corner: positive occupancy must
        # extend the lower face beyond the original 9 mm point padding.
        self.cell = (16, 32, 16)
        self.points = np.asarray(ORIGIN) + (np.array([self.cell]) + 0.98) * VOXEL_M
        self.boxes = shadow_boxes(self.points, 0.009)

    def fuse(self):
        return envelope(self.result, self.views, self.q, self.points, self.boxes)

    def test_learned_empty_never_erases_measured_human_or_obstacle(self):
        boxes, info = self.fuse()
        self.assertEqual(boxes, self.boxes)
        self.assertEqual(info["observed_boxes_erased"], 0)

    def test_unsupported_inference_stays_unknown_without_changing_geometry(self):
        self.classes[1, 2, 3] = 2
        boxes, info = self.fuse()
        self.assertEqual(boxes, self.boxes)
        self.assertEqual(info["unverified_occupied_voxels"], 1)
        self.assertFalse(info["clearance_claim"])

    def test_positive_supported_voxel_expands_collision_input_not_just_display(self):
        self.classes[self.cell] = 2
        boxes, info = self.fuse()
        self.assertEqual(info["expanded_live_groups"], [0])
        self.assertTrue(np.all(np.array(boxes)[:, :3] <= np.array(self.boxes)[:, :3]))
        self.assertTrue(np.all(np.array(boxes)[:, 3:] >= np.array(self.boxes)[:, 3:]))
        # Synthetic downstream boundary witness: the same scene field read by
        # the actual planner now covers a point outside the old envelope.
        x = (boxes[0][0] + self.boxes[0][0]) / 2
        calls = []

        def planner(request):
            calls.append(request)
            b = request["temporal_scene"]["boxes_mm"][0]
            if request["op"] != "validate" or b[0] <= x:
                raise ValueError("temporal_workspace blocks witness")
            return {"checked": 2}

        scene = {
            "frame": BASE,
            "stamp_ns": 1000,
            "capture_sha256": "a",
            "covered": False,
            "clear_count": 0,
            "boxes_mm": self.boxes,
        }
        path = np.zeros((2, 15))
        self.assertEqual(
            evaluate(planner, scene, "a", 1000, self.q[:15], path, loaded=False)[
                "action"
            ],
            "proceed",
        )
        scene["boxes_mm"] = boxes
        self.assertEqual(
            evaluate(planner, scene, "a", 1000, self.q[:15], path, loaded=False)[
                "action"
            ],
            "hold",
        )
        self.assertEqual(calls[-1]["temporal_scene"]["boxes_mm"], boxes)
        scene["unknown_between_rays"] = True
        with self.assertRaisesRegex(ValueError, "Sparse"):
            scene_command(scene, "a", 1000)

    def test_wrong_exposure_joint_grid_or_failed_decoder_is_rejected(self):
        for bad in (
            {**self.result, "processed": False, "failure": "lost view"},
            {**self.result, "q_sha256": "wrong"},
            {**self.result, "model": {**self.result["model"], "voxel_m": 0.1}},
        ):
            with self.assertRaises(ValueError):
                envelope(bad, self.views, self.q, self.points, self.boxes)
        self.result["views"][0]["stamp_ns"] += 1
        with self.assertRaises(ValueError):
            self.fuse()


if __name__ == "__main__":
    unittest.main()
