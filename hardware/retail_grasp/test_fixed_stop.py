"""Exercise the new workspace interlock without a hardware command publisher."""

import time

import pytest

from active.hand_stop import HandStop
from fixed_stop import STOP_AGE_NS, StopLease, WorkspaceStop


def row_at(stamp, *, hand=True, valid=True):
    result = dict(stamps=[stamp, stamp+100], camera_pair_valid=valid, hand_epoch=stamp,
                  hands=[[41, 20, 37, 38]] if hand else [], wrist_boxes=[])
    box = dict(stamps=result["stamps"], hand_epoch=stamp, image_boxes=[result["hands"], []],
               boxes_m=[[[.2, -.1, .1], [.26, -.04, .18]]], unresolved=[[], []])
    return result, box


def test_workspace_positive_and_loss_of_3d_never_clear_the_driver():
    t = time.time_ns()
    ws = WorkspaceStop([[.10, -.2, 0.], [.5, .1, .5]])
    row, hit = row_at(t - 1_000)
    assert ws.reason(row, hit, t-10, t-10, t) == "Hand inside the work area"
    assert ws.reason(row, None, t-10, t-10, t) == "Hand detected. Waiting for 3D localization"
    assert ws.reason(row, hit, 0, t-10, t) == "Awaiting paired Thor inference"
    assert ws.reason(row, hit, t-10, 0, t) == "Joint feedback unavailable"
    assert ws.reason({**row, "camera_pair_valid": False}, hit, t-10, t-10, t).startswith("Waiting")


def test_workspace_clear_requires_distinct_fresh_observations():
    t = time.time_ns()
    ws = WorkspaceStop([[.10, -.2, 0.], [.5, .1, .5]])
    for i in range(1, 4):
        row, outside = row_at(t - 500 + i * 110)
        outside["boxes_m"] = [[[.58, .14, .12], [.71, .27, .25]]]
        decision = ws.reason(row, outside, t-10, t-10, t)
        assert (decision is None) == (i == 3)
        assert ws.reason(row, outside, t-10, t-10, t) == decision
    outside["boxes_m"] = [[[.51, -.08, .12], [.64, .06, .25]]]
    assert ws.reason(row, outside, t-10, t-10, t) == "Hand inside the work area"


def test_stale_or_foreign_heartbeat_cannot_clear_and_stop_latches():
    t = time.time_ns()
    lease = StopLease()
    lease.receive(False, b"viewer", t - STOP_AGE_NS, t)
    with pytest.raises(HandStop):
        lease.check(t)
    lease.receive(False, b"viewer", t-10, t)
    lease.check(t)
    lease.active = True
    lease.receive(True, b"viewer", t-7, t)
    lease.receive(False, b"viewer", t-5, t)
    with pytest.raises(HandStop):
        lease.check(t)
    assert lease.latched


def test_ros_humble_stop_and_heartbeat_in_isolated_domain():
    import json
    import rclpy
    from std_msgs.msg import Bool, String
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from fixed_motion import CheckedPublisher, Interlock
    from fixed_profile import HEARTBEAT_TOPIC, STOP_TOPIC

    rclpy.init(domain_id=219)
    drive = rclpy.create_node("new_nuc_motion_test")
    viewer = rclpy.create_node("cod_grasp_rviz")

    def spin_for(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(drive, timeout_sec=.012)

    drive.pump = spin_for
    try:
        from unittest.mock import Mock
        publisher = Mock()
        gate = Interlock(drive, "expected")
        command = CheckedPublisher(publisher, gate)
        writer = viewer.create_publisher(Bool, STOP_TOPIC,
                                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        heartbeat = viewer.create_publisher(String, HEARTBEAT_TOPIC, 8)
        deadline = time.monotonic() + 3.
        while not gate.peer() and time.monotonic() < deadline:
            spin_for(.03)
        assert gate.peer()
        def clear(profile_digest):
            heartbeat.publish(String(data=json.dumps(dict(session="f"*32, stamp_ns=time.time_ns(), stop=False,
                                                           profile_sha256=profile_digest))))
            spin_for(.08)

        writer.publish(Bool(data=False))
        clear("different")
        with pytest.raises(HandStop):
            command.publish("motion")
        publisher.publish.assert_not_called()
        clear("expected")
        gate.stop.active = True
        command.publish("motion")
        writer.publish(Bool(data=True))
        spin_for(.08)
        clear("expected")
        with pytest.raises(HandStop):
            command.publish("motion")
        publisher.publish.assert_called_once_with("motion")
        assert gate.stop.latched
    finally:
        viewer.destroy_node()
        drive.destroy_node()
        rclpy.shutdown()


def test_selected_robot_requires_a_matching_ssh_and_dds_readback():
    from types import SimpleNamespace

    from fixed_motion import verify_controllers
    from native import BROADCAST, CLAIMS, TYPE

    peer = bytes.fromhex("010f65711701ca8d00000000")
    node = SimpleNamespace(direct_peer=peer, xml=None)
    observed = dict(peer=peer.hex(), robot_description="<robot/>",
                    controllers=[dict(name=name, state="active", type=TYPE[name],
                                      claimed_interfaces=list(CLAIMS.get(name, ())))
                                 for name in (*CLAIMS, BROADCAST)])
    assert verify_controllers(node, observed) == "<robot/>"
    with pytest.raises(RuntimeError, match="DDS peer"):
        verify_controllers(node, {**observed, "peer": "other"})
    node.xml = "<other/>"
    with pytest.raises(RuntimeError, match="descriptions differ"):
        verify_controllers(node, observed)


def test_home_checks_both_paths_and_preserves_the_selected_observation_pose():
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fixed_motion import Drive

    drive = Drive.__new__(Drive)
    start = (0.,) * 14 + (.025,)
    left = (.03,) + (0.,) * 6
    right = (.04,) + (0.,) * 6
    drive.config = SimpleNamespace(right_park=right, home_left="isaac_start",
                                   left={"isaac_start": left, "observe": (.3,) + (0.,) * 6})
    drive.left_name = "observe"
    drive.node = SimpleNamespace(stage="startup")
    drive.placed = False
    drive.player = SimpleNamespace(grip=None, command=start, finger=Mock())
    pose = start
    history = []

    def validate(request, poll):
        json.dumps(request, allow_nan=False)
        points = request["points"]
        assert points[0] == list(pose)
        assert request["pouch_in_tool"] is None
        history.append(("checked", request["phase"], tuple(points[-1])))
        return {"checked": len(points)}

    def move(side, start, goal):
        nonlocal pose
        assert pose == start
        pose = goal
        history.append(("moved", side, goal))

    drive.planner = SimpleNamespace(request=validate)
    drive.poll = lambda: (pose, (0.,) * 15)
    drive.span = move
    drive.endpoint = Mock()
    drive.home()

    right_parked = (*start[:7], *right, start[-1])
    both_parked = (*left, *right, start[-1])
    assert history == [
        ("checked", "home_right", right_parked),
        ("moved", "right", right_parked),
        ("checked", "left_isaac_start", both_parked),
        ("moved", "left", both_parked),
        ("checked", "home_hold", both_parked),
    ]
    drive.endpoint.assert_called_once_with(both_parked, finger=True)
    assert drive.left_name == "observe"
    drive.player.finger.publish.assert_not_called()

    drive.player.grip = object()
    history.clear()
    with pytest.raises(RuntimeError, match="Clear the workcell"):
        drive.home()
    assert not history


def test_recorded_obstacle_topic_discards_a_command_prepared_before_resume():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from active.hand_stop import LiftHold
    from fixed_isaac_motion import ObstacleTopic
    from fixed_motion import CheckedPublisher
    from fixed_profile import OBSTACLE_TOPIC

    class Feedback:
        stage = "right_approach"

        def __init__(self):
            self.release_at = None
            self.ready = Mock()

        def create_subscription(self, message, topic, callback, qos):
            assert topic == OBSTACLE_TOPIC
            self.receive = callback

        def pump(self, _):
            if self.release_at is not None and time.monotonic() >= self.release_at:
                self.receive(SimpleNamespace(data=False))
                self.release_at = None

        def state(self):
            return 0, (0.,) * 15, (0.,) * 15

    node = Feedback()
    stop = ObstacleTopic(node)
    stop.player = SimpleNamespace(scene_resumes=0)
    output = Mock()
    command = CheckedPublisher(output, stop)
    command.publish("while clear by default")
    node.receive(SimpleNamespace(data=True))
    node.release_at = time.monotonic() + .05
    with pytest.raises(LiftHold):
        command.publish("prepared before stop")
    command.publish("newly checked")
    assert [item.args[0] for item in output.publish.call_args_list] == ["while clear by default", "newly checked"]
    assert stop.player.scene_resumes == 1


def test_recorded_move_rechecks_the_unfinished_path_from_measured_stop():
    from types import SimpleNamespace

    from active.hand_stop import LiftHold
    from fixed_isaac_motion import RecordedDrive

    drive = RecordedDrive.__new__(RecordedDrive)
    drive.node = SimpleNamespace(stage="startup")
    drive.interlock = SimpleNamespace(revision=0)
    drive.player = SimpleNamespace(grip=None, command=None)
    drive.placed = False
    pose = (0.,) * 14 + (.02,)
    starts, commands = [], []

    def validate(points, phase, **kwargs):
        rows = list(points)
        starts.append(tuple(rows[0]))
        assert phase == "right_approach" and rows[-1][7] == .10

    def attempt(side, start, goal):
        nonlocal pose
        assert side == "right"
        commands.append(goal[7])
        if len(commands) == 1:
            pose = (*pose[:7], .02, *pose[8:])
            drive.interlock.revision += 1
            raise LiftHold("test interruption")
        pose = goal

    drive.validate = validate
    drive.poll = lambda: (pose, (0.,) * 15)
    drive.span = attempt
    drive.move("right", [(.05,) + (0.,) * 6, (.10,) + (0.,) * 6], "right_approach")
    assert [p[7] for p in starts] == [0., .02]
    assert commands == [.05, .05, .10]


def test_recorded_motion_obstacle_bool_over_isolated_humble_dds():
    from threading import Timer
    from types import SimpleNamespace
    from unittest.mock import Mock

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Bool

    from active.hand_stop import LiftHold
    from fixed_isaac_motion import ObstacleTopic
    from fixed_motion import CheckedPublisher
    from fixed_profile import OBSTACLE_TOPIC

    rclpy.init(domain_id=219)
    motion = rclpy.create_node("recorded_motion_test")
    source = rclpy.create_node("recorded_motion_obstacle_test")

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(motion, timeout_sec=.005)

    motion.pump = pump
    motion.state = lambda: (0, (0.,) * 15, (0.,) * 15)
    motion.ready = Mock()
    motion.stage = "right_approach"
    timer = None
    try:
        obstacle = ObstacleTopic(motion)
        obstacle.player = SimpleNamespace(scene_resumes=0)
        output = Mock()
        command = CheckedPublisher(output, obstacle)
        command.publish("no perception")
        publisher = source.create_publisher(
            Bool, OBSTACLE_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        limit = time.monotonic() + 3.
        while not publisher.get_subscription_count() and time.monotonic() < limit:
            pump(.04)
        assert publisher.get_subscription_count() == 1
        publisher.publish(Bool(data=True))
        while not obstacle.pending and time.monotonic() < limit:
            pump(.03)
        assert obstacle.pending
        timer = Timer(.1, lambda: publisher.publish(Bool(data=False)))
        timer.start()
        with pytest.raises(LiftHold):
            command.publish("stale segment")
        assert obstacle.player.scene_resumes == 1
        command.publish("revalidated segment")
        assert [call.args[0] for call in output.publish.call_args_list] == ["no perception", "revalidated segment"]
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        source.destroy_node()
        motion.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("outcome", ["settled", "stalled", "obstacle"])
def test_recorded_waypoint_compensates_a_small_measured_lag(monkeypatch, outcome):
    from types import SimpleNamespace

    from active.hand_stop import LiftHold
    from fixed_isaac_motion import RecordedDrive
    from fixed_motion import Drive, FixedWaypointLag, PARK_TOL

    start = (0.,) * 8 + (-.007820249,) + (0.,) * 5 + (.0225,)
    target = (0.,) * 8 + (.037468851,) + (0.,) * 5 + (.0225,)
    failed = (0.,) * 8 + (.014305333,) + (0.,) * 5 + (.0225,)
    drive = RecordedDrive.__new__(RecordedDrive)
    drive.node = SimpleNamespace(stage="home_right")
    drive.config = SimpleNamespace(limits=[(-3., 3.)]*14 + [(0., .044)])
    drive.interlock = SimpleNamespace(revision=0)
    drive.player = SimpleNamespace(grip=None, command=start)
    drive.placed = False
    pose = start
    validations, commands = [], []

    def attempt(self, side, begin, command, *, settle_at=None):
        nonlocal pose
        commands.append((side, begin, command, settle_at))
        if settle_at is None or outcome == "stalled":
            pose = failed
            raise FixedWaypointLag("measured tracking lag")
        pose = tuple(value - (target[i] - failed[i]) for i, value in enumerate(command))
        assert abs(pose[8] - target[8]) <= PARK_TOL

    def validate(path, phase, **_):
        points = list(path)
        assert phase == "home_right"
        validations.append((tuple(points[0]), tuple(points[-1])))
        if outcome == "obstacle":
            drive.interlock.revision += 1

    monkeypatch.setattr(Drive, "span", attempt)
    drive.validate = validate
    drive.poll = lambda: (pose, (0.,) * 15)
    if outcome == "settled":
        assert drive.span("right", start, target)
    else:
        with pytest.raises(LiftHold if outcome == "obstacle" else FixedWaypointLag):
            drive.span("right", start, target)

    assert len(validations) == 1
    measured, candidate = validations[0]
    assert measured == failed
    assert candidate[8] == pytest.approx(.05646293576)
    assert candidate[:8] == target[:8] and candidate[9:] == target[9:]
    if outcome == "obstacle":
        assert commands == [("right", start, target, None)]
    else:
        assert commands == [("right", start, target, None), ("right", failed, candidate, target)]
