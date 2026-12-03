"""The observer needs a loaded, independent temporal tracker for each camera."""
import sys
import types
import unittest
from unittest.mock import Mock, patch

from retail_observer import load_hand_detectors


class CameraTrackersTest(unittest.TestCase):
    def make_backend(self, first, second):
        name = "realtime_safety.edgetam_tracker.hand_semantic_gate"
        backend = types.ModuleType(name)
        backend.MediaPipeHandDetector = Mock(side_effect=[first, second])
        backend.MediaPipeHandDetectorConfig = Mock()
        return {name: backend}

    def test_one_loaded_tracker_per_camera(self):
        chest, fixed_left = Mock(), Mock()
        with patch.dict(sys.modules, self.make_backend(chest, fixed_left)):
            self.assertEqual(load_hand_detectors(), [chest, fixed_left])
        chest.load.assert_called_once_with()
        fixed_left.load.assert_called_once_with()

    def test_partial_initialization_releases_both_trackers(self):
        chest, fixed_left = Mock(), Mock()
        fixed_left.load.side_effect = RuntimeError("landmark model unavailable")
        with patch.dict(sys.modules, self.make_backend(chest, fixed_left)):
            with self.assertRaisesRegex(RuntimeError, "landmark"):
                load_hand_detectors()
        chest.close.assert_called_once_with()
        fixed_left.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
