import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from active.worker import route
from route import ARM


class ViewPoseTests(unittest.TestCase):
    def test_pose_is_solved_for_left_hand_then_connection_is_checked(self):
        goals, checks = [], []
        task = SimpleNamespace(
            q={}, req={"scene": {}}, record=dict, update=lambda *a, **kw: None
        )

        def ik(seed, goal, *, side, link):
            self.assertEqual(side, "left")
            self.assertEqual(link, "openarm_left_hand")
            goals.append(goal)
            return np.full(7, 0.01)

        task.ik = ik
        task.valid = lambda side, q, bag: checks.append((side, q)) or True
        with patch("active.worker.grasp_transform", return_value=np.eye(4)):
            result = route(
                task,
                {
                    "op": "view_pose",
                    "q": [0.0] * 15,
                    "hand_pose": np.eye(4).tolist(),
                    "loaded": False,
                },
            )
        self.assertEqual(len(goals), 1)
        self.assertTrue(checks)
        self.assertTrue(all(side == "left" for side, _ in checks))
        np.testing.assert_allclose(result["path"][-1], 0.01)
        self.assertEqual([task.q[name] for name in ARM["right"]], [0.0] * 7)

    def test_reflected_or_nonrigid_pose_never_calls_ik(self):
        task = SimpleNamespace(q={}, req={"scene": {}}, record=dict)
        for scale in (-1.0, 1.1):
            pose = np.eye(4)
            pose[0, 0] = scale
            with (
                patch("active.worker.grasp_transform", return_value=np.eye(4)),
                self.assertRaisesRegex(ValueError, "Invalid observer"),
            ):
                route(
                    task,
                    {"op": "view_pose", "q": [0.0] * 15, "hand_pose": pose.tolist()},
                )


if __name__ == "__main__":
    unittest.main()
