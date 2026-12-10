from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from active.hand_pause import hand_transit
from active.open_seam import PHASES, observed_pouch_frame, update_contact


def test_only_a_recent_observation_of_the_released_item_moves_the_contact_frame():
    start = np.eye(4)
    seen = start.copy()
    seen[:3, 3] = [.280, -.069, .208]
    row = dict(object_id="stocked_pouch_1", phase="placed", eyes=["chest", "wrist"],
               stamp_ns=2_000_000_000, base_from_pouch=seen.tolist())
    result, source = observed_pouch_frame(row, start, 2_500_000_000)
    np.testing.assert_array_equal(result, seen)
    assert source == "chest+wrist+thor"
    for change in ({"object_id": "rear"}, {"phase": "held"}, {"eyes": []}, {"stamp_ns": 1},
                   {"stamp_ns": 3_000_000_000}, {"base_from_pouch": np.zeros((4, 4)).tolist()}):
        result, source = observed_pouch_frame({**row, **change}, start, 2_500_000_000)
        np.testing.assert_array_equal(result, start)
        assert source == "registered_release"


def test_planned_retraction_leaves_the_pouch_at_its_seated_pose():
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("z", -45, degrees=True).as_matrix()
    start[:3, 3] = [.28, -.07, .20]
    seated = np.eye(4)
    seated[:3, 3] = [.345, -.07, .212]
    task = SimpleNamespace(seam_contact=dict(geometry=(start, seated, .205, .320), advance=0., bin=None))
    with patch("active.open_seam.contact_object") as world:
        tool = np.eye(4)
        tool[0, 3] = .320
        update_contact(task, "seat_lower_seam", tool)
        np.testing.assert_allclose(world.call_args.args[1], seated, atol=1e-10)
        tool[0, 3] = .205
        update_contact(task, "release_lower_seam", tool)
        world.assert_called_once()
        observed = seated.copy()
        observed[0, 3] -= .005
        update_contact(task, "clear_shelf", tool, observed)
        np.testing.assert_allclose(world.call_args.args[1], observed, atol=1e-10)


def test_all_open_finger_segments_resume_from_a_guarded_pause():
    guard = SimpleNamespace(grasp_test=True)
    assert all(hand_transit(SimpleNamespace(phase=p), guard) for p in PHASES)
