"""Regression checks for preserving occluded hand locations and holding on stale views."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stocking_planner import MoveItSession
from stocking_watch import Watch
from visible_hand_space import HandSpace


class HandObservationTest(unittest.TestCase):
    def setUp(self):
        self.camera = np.eye(4)
        self.intrinsics = np.array([[35., 0, 14.], [0, 35., 12.], [0, 0, 1.]])
        self.probe = np.array([[0., 0., .4], [.05, 0., .4]])
        self.space = HandSpace()
        self.space.points = self.probe
        self.space.occupied = np.zeros(len(self.probe), bool)

    def frame(self, depth, mask_columns=(), *, fresh=True, view="chest"):
        mm = np.full((24, 32), depth, dtype=np.uint16)
        rgb = np.full((24, 32, 3), 110, dtype=np.uint8)
        masks = []
        if mask_columns:
            region = np.zeros(mm.shape, bool)
            region[:, list(mask_columns)] = True
            masks.append(region)
        return (view, rgb, mm, self.intrinsics, self.camera, masks, masks if fresh else [])

    def test_missing_depth_and_repeated_frames_cannot_clear_a_hand(self):
        self.assertFalse(self.space.update([self.frame(800)])[0])
        blocked, _, count = self.space.update([self.frame(400, (14,))])
        self.assertTrue(blocked)
        self.assertEqual(count, 1)
        for _ in range(10):
            self.assertEqual(self.space.update([self.frame(0)])[2], 1)
        self.assertEqual(self.space.update([self.frame(350)])[2], 1)
        # A second calibrated view sees beyond the occupied location.
        self.assertFalse(self.space.update([self.frame(0), self.frame(800, view="left")])[0])

    def test_current_metric_hand_survives_contradictory_clear_ray(self):
        self.space.update([self.frame(800), self.frame(800,view="left")])
        hit = self.frame(400,(14,))
        blocked,_,count = self.space.update([hit,self.frame(800,view="left")])
        self.assertTrue(blocked)
        self.assertEqual(count,1)
        self.assertFalse(self.space.update([self.frame(800),self.frame(800,view="left")])[0])

    def test_optical_flow_holds_but_cannot_add_new_range_samples(self):
        self.space.update([self.frame(800)])
        blocked, bounds, count = self.space.update([self.frame(400, (14, 18), fresh=False)])
        self.assertTrue(blocked)
        self.assertIsNone(bounds)
        self.assertEqual(count, 0)

    def test_calibration_change_during_observation_is_rejected(self):
        self.space.update([self.frame(800)])
        self.camera[0, 3] = .02
        with self.assertRaisesRegex(ValueError, "calibration"):
            self.space.update([self.frame(810)])

    def test_stale_observer_requires_new_clear_window_before_replanning(self):
        with tempfile.TemporaryDirectory() as channel:
            watch = Watch(channel, hz=120)
            clear = dict(blocked=False, unlocated=False, bounds=None, visible_rays=125, causes=[])
            with patch.object(watch, "frame_result", return_value=clear):
                for tick in range(0, 91, 15):
                    watch.poll(tick, "carry", None)
                self.assertTrue(watch.clear)
            with patch.object(watch, "frame_result", side_effect=ValueError("stale frame")):
                self.assertFalse(watch.poll(105, "carry", None))
            with self.assertRaisesRegex(RuntimeError, "hand observation"):
                MoveItSession(channel).plan([], [], [], 0., 1, [], clear=watch.clear)
            with patch.object(watch, "frame_result", return_value=clear):
                for tick in range(120, 196, 15):
                    self.assertFalse(watch.poll(tick, "carry", None))
                self.assertTrue(watch.poll(210, "carry", None))
                self.assertFalse(watch.poll(270, "carry", None))


if __name__ == "__main__":
    unittest.main()
