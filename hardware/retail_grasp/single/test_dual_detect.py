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
