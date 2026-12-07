"""Fresh HOI records and projection checks used by the hands benchmark."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from sim3d.interaction import HandDetector, hand_evidence, hoi_detr_frame


class InteractionTests(unittest.TestCase):
    def test_second_contacting_hand_is_searched_after_first_detection(self):
        detector = HandDetector.__new__(HandDetector)
        detector.crop, detector.search_all = True, True
        first = SimpleNamespace(bbox_xyxy=np.array([480, 80, 560, 185]))
        # Crop origin is (213, 0), and the second hand overlaps the first box.
        second = SimpleNamespace(bbox_xyxy=np.array([287, 100, 367, 205]))
        detector.detector = SimpleNamespace(
            infer_rgb=Mock(side_effect=[[first], [second], [], []])
        )
        boxes, elapsed = detector.detect(np.zeros((360, 640, 3), np.uint8))
        self.assertEqual(boxes, [[480, 80, 560, 185], [500, 100, 580, 205]])
        self.assertEqual(detector.detector.infer_rgb.call_count, 4)
        self.assertGreaterEqual(elapsed, 0)

    def test_legacy_search_does_not_change_other_callers(self):
        detector = HandDetector.__new__(HandDetector)
        detector.crop, detector.search_all = True, False
        first = SimpleNamespace(bbox_xyxy=np.array([480, 80, 560, 185]))
        detector.detector = SimpleNamespace(infer_rgb=Mock(return_value=[first]))
        boxes, _ = detector.detect(np.zeros((360, 640, 3), np.uint8))
        self.assertEqual(boxes, [[480, 80, 560, 185]])
        self.assertEqual(detector.detector.infer_rgb.call_count, 1)

    def test_skipped_video_frame_never_becomes_a_fresh_observation(self):
        self.assertIsNone(hoi_detr_frame({"processed": False}, width=640, height=360))

    def test_relation_indices_survive_detector_thresholding(self):
        r = {
            "detections": [
                {"class_id": 0, "box": [0, 20, 90, 110], "score": 0.8},
                {"class_id": 1, "box": [60, 25, 140, 110], "score": 0.1},
                {"class_id": 1, "box": [70, 45, 160, 150], "score": 0.9},
            ],
            "hf": [{"a": 0, "b": 1, "prob": 0.9}, {"a": 0, "b": 2, "prob": 0.8}],
        }
        result = hoi_detr_frame(r, width=640, height=360)
        self.assertEqual([x["id"] for x in result["detections"]], [0, 2])
        self.assertEqual(
            result["links"], [{"from": 0, "to": 2, "type": "hf", "score": 0.8}]
        )

    def test_semantics_cannot_invent_a_metric_box(self):
        camera = {
            "base_from_chest": np.eye(4),
            "K": [[440, 0, 320], [0, 440, 180], [0, 0, 1]],
        }
        scene = {"boxes_mm": []}
        path = [[0.0, 0.0, 0.4], [0.1, 0.0, 0.4]]
        match, miss = hand_evidence(
            [[330, 170, 365, 200], [0, 0, 70, 90]], camera, scene, path
        )
        self.assertTrue(match["route_view_overlap"])
        self.assertEqual(match["map_boxes"], 0)
        self.assertFalse(miss["route_view_overlap"])
        self.assertEqual(scene["boxes_mm"], [])


if __name__ == "__main__":
    unittest.main()
