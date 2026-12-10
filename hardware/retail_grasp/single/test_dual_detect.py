import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import hand_watch


class DualDetectTest(unittest.TestCase):
    def test_both_views_finish_with_distinct_boxes(self):
        barrier = threading.Barrier(2, timeout=3)

        def process(detector, views, boxes):
            self.assertEqual(views, [detector])
            barrier.wait()
            boxes[0] = detector
            return detector if detector == "wrist" else False

        boxes = {}
        names = ["chest", "wrist"]
        with patch.object(hand_watch, "detect", process), ThreadPoolExecutor(1) as pool:
            self.assertEqual(hand_watch.dual_detect(names, names, boxes, pool), "wrist")
        self.assertEqual(boxes, {0: "chest", 1: "wrist"})

    def test_wrist_error_cannot_become_clear(self):
        def process(detector, views, boxes):
            if detector == 1:
                raise RuntimeError("wrist fault")
            return False

        with patch.object(hand_watch, "detect", process), ThreadPoolExecutor(1) as pool:
            with self.assertRaisesRegex(RuntimeError, "wrist fault"):
                hand_watch.dual_detect([0, 1], [0, 1], {}, pool)

    def test_right_crop_restores_full_image_offset(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        lite = Mock()
        empty = SimpleNamespace(multi_hand_landmarks=None)
        hand = SimpleNamespace(landmark=[SimpleNamespace(x=.25, y=.5)])
        lite.process.side_effect = [empty, SimpleNamespace(multi_hand_landmarks=[hand]), empty]
        self.assertEqual(list(hand_watch.crop_hands(lite, np.zeros((360, 640, 3)))),
                         [[(370., 180.)]])

    def test_crop_failure_cannot_become_clear(self):
        with patch.object(hand_watch, "detect", return_value=False), \
             patch.object(hand_watch, "detect_crops", side_effect=RuntimeError("crop fault")), \
             ThreadPoolExecutor(3) as pool:
            with self.assertRaisesRegex(RuntimeError, "crop fault"):
                hand_watch.dual_detect([(1, 2), (3, 4)], [{}, {}], {}, pool)
