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


def test_wrist_reaim_and_seating_use_only_the_intended_controller():
    from unittest.mock import Mock
    from motion import Player

    player = Player.__new__(Player)
    player.release_epoch = None
    player.arm = {"left": Mock(), "right": Mock()}
    player.active = SimpleNamespace(grasp_test=True, phase="left_shelf_view")
    samples = [(0., [0.]*15, [0.]*15, [0.]*15)]
    path = SimpleNamespace(window=lambda _: (samples, .32))
    with patch("motion.arm_window", side_effect=lambda points, start, side: side):
        assert player.send_window(path, 0., 0) == .32
        player.arm["left"].publish.assert_called_once_with("left")
        player.arm["right"].publish.assert_not_called()
        player.active.phase = "seat_lower_seam"
        assert player.send_window(path, 0., 0) == .32
        player.arm["left"].publish.assert_called_once_with("left")
        player.arm["right"].publish.assert_called_once_with("right")



def test_unloaded_push_accepts_only_open_finger_deflection():
    from motion import seating_fingers_are_open

    assert seating_fingers_are_open("seat_lower_seam", .044, .040, .044)
    assert seating_fingers_are_open("release_lower_seam", .040, .040, .044)
    assert not seating_fingers_are_open("seat_lower_seam", .036, .040, .044)
    assert not seating_fingers_are_open("seat_lower_seam", .047, .040, .044)
    assert not seating_fingers_are_open("release_on_shelf", .044, .040, .044)


def test_aisle_return_rechecks_live_endpoints_and_replans_if_blocked():
    from unittest.mock import Mock
    from active.worker import empty_wrist_return

    start, goal = np.linspace(.1, .4, 7), np.linspace(-.2, .1, 7)
    task = SimpleNamespace(req=dict(grasp_test=True, scene=dict(fixture="x9-b3-037")),
                           valid=Mock(return_value=True))
    path = empty_wrist_return(task, start, goal)
    np.testing.assert_allclose(path[[0, -1]], [start, goal])
    assert len(path) == 4 and task.valid.call_count > 100
    assert all(c.args[0] == "right" and c.args[2:] == (None, .028) for c in task.valid.call_args_list)
    task.valid.return_value = False
    with patch("active.worker.planned_connection") as replan:
        assert empty_wrist_return(task, start, goal) is replan.return_value
        replan.assert_called_once_with(task, "right", start, goal, planner_id=None)


def test_unloaded_grasp_returns_use_the_fine_profile_on_both_arms():
    from unittest.mock import Mock
    from active.worker import check_return
    from planner import RETURN_PLANNER
    from route import JOINTS

    measured = np.linspace(-.2, .2, 15)
    rest = np.zeros(15)
    q = dict(zip(JOINTS, measured))
    task = SimpleNamespace(req=dict(grasp_test=True, scene={}), q=q.copy(), update=Mock())

    def connect(worker, side, start, goal, *, planner_id):
        assert worker is task and planner_id == RETURN_PLANNER
        return np.array([start, goal])

    with patch("active.worker.planned_connection", side_effect=connect) as solver:
        paths = check_return(task, measured[7:14], rest, None)
    assert [call.args[1] for call in solver.call_args_list] == ["right", "left"]
    np.testing.assert_allclose(paths["left"], [measured[:7], rest[:7]])
    np.testing.assert_allclose(paths["right"], [measured[7:14], rest[7:14]])
    assert task.q == q
