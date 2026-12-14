"""Exercise the new workspace interlock without a hardware command publisher."""

import time

import pytest

from active.hand_stop import FRESH_NS, HandStop
from fixed_stop import CONFIRM_CLEAR, HAND_UNRESOLVED, STOP_AGE_NS, WAIT_PAIR, StopLease, WorkspaceStop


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
    assert ws.reason(row, None, t-10, t-10, t) == HAND_UNRESOLVED
    assert ws.reason(row, hit, 0, t-10, t) == HAND_UNRESOLVED
    assert ws.reason(row, hit, t-10, 0, t) == "Joint feedback unavailable"
    assert ws.reason({**row, "camera_pair_valid": False}, hit, t-10, t-10, t) == HAND_UNRESOLVED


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


def test_a_repeated_wrist_exposure_cannot_clear_the_workspace():
    t = time.time_ns()
    ws = WorkspaceStop([[.1, -.2, 0.], [.5, .1, .5]])
    row, _ = row_at(t - 1000, hand=False)
    assert ws.reason(row, None, t-10, t-10, t)
    for step in (11, 22, 33):
        mixed = {**row, "stamps": [row["stamps"][0] + step, row["stamps"][1]]}
        assert ws.reason(mixed, None, t-10, t-10, t)
    assert ws.clear_pairs == 1


def clear_without_thor(ws, now):
    for offset in (80_000_000, 50_000_000, 20_000_000):
        row, _ = row_at(now - offset, hand=False)
        assert ws.reason(row, None, 0, now, now) == (None if offset == 20_000_000 else CONFIRM_CLEAR)
    return row


def test_no_hand_does_not_need_thor_or_extend_previous_camera_clearance():
    now = time.time_ns()
    ws = WorkspaceStop([[.1, -.2, 0.], [.5, .1, .5]])
    row = clear_without_thor(ws, now)
    clear = ws.last_clear
    mixed = {**row, "stamps": [now, row["stamps"][1]], "camera_pair_valid": False}
    while_fresh = clear[0] + FRESH_NS - 1
    assert ws.reason(mixed, None, 0, while_fresh, while_fresh) is None
    assert ws.last_clear == clear and ws.clear_pairs == 3
    expired = while_fresh + 1
    assert ws.reason(mixed, None, 0, expired, expired) == WAIT_PAIR
    assert ws.last_clear == clear and ws.clear_pairs == 0


def test_no_hand_clearance_is_revoked_by_a_hand_without_current_3d():
    now = time.time_ns()
    ws = WorkspaceStop([[.1, -.2, 0.], [.5, .1, .5]])
    clear_without_thor(ws, now)
    row, _ = row_at(now, hand=True)
    assert ws.reason(row, None, 0, now, now + 100) == HAND_UNRESOLVED
    assert ws.clear_pairs == 0


@pytest.mark.parametrize("eye", (0, 1))
def test_hand_in_either_new_unpaired_view_cancels_previous_clearance(eye):
    now = time.time_ns()
    ws = WorkspaceStop([[.1, -.2, 0.], [.5, .1, .5]])
    row = clear_without_thor(ws, now)
    positive = [0, 0]
    positive[eye] = now
    assert ws.reason(row, None, 0, now, now, hand_stamps=positive) == HAND_UNRESOLVED
    assert ws.clear_pairs == 0
    assert ws.reason(row, None, now, now, now) == CONFIRM_CLEAR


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


def test_verified_fixed_hand_pause_waits_for_three_new_pairs_after_measured_rest(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fixed_motion import CheckedPublisher, Interlock

    epoch = 1_797_150_000_000_000_000
    elapsed = 0
    before = (0.,) * 14 + (.026,)
    publish = Mock()
    emitted_pairs = []
    monkeypatch.setattr(time, "monotonic", lambda: elapsed / 1000.)
    monkeypatch.setattr(time, "time_ns", lambda: epoch + elapsed * 1_000_000)

    def emit(condition, pair=None):
        gate.receive_heartbeat(SimpleNamespace(data=json.dumps(dict(
            session="b"*32, stamp_ns=time.time_ns(), stop=condition != "clear",
            condition=condition, clear_pair_ns=pair, profile_sha256="accepted"))))

    def pump(_):
        nonlocal elapsed
        elapsed += 40
        if elapsed <= 800:
            emit("hand")
        elif elapsed < 1000:
            emit("confirming")
        else:
            # These first clear frames predate the measured stop. The wrist
            # then repeats across several updates from the chest camera.
            if elapsed <= 1080:
                exposure = (880, 890)
            elif elapsed <= 1200:
                exposure = (1090 + (elapsed - 1120) // 4, 1090)
            elif elapsed <= 1280:
                exposure = (1220, 1230)
            else:
                exposure = (elapsed - 30, elapsed - 25)
            pair = [epoch + value * 1_000_000 for value in exposure]
            emitted_pairs.append(exposure)
            emit("clear", pair)
        publish.publish.assert_not_called()

    def state():
        q = (*before[:7], min(.015, elapsed * .00002), *before[8:])
        velocity = (0.,) * 7 + ((.04 if elapsed <= 700 else 0.),) + (0.,) * 7
        return time.time_ns(), q, velocity

    node = SimpleNamespace(stage="approach", direct_peer=b"robot", pump=pump, state=state, ready=Mock(),
                           create_subscription=Mock())
    gate = Interlock(node, "accepted", resume_approach=True)
    gate.peer = lambda: b"viewer"
    gate.stop.active = True
    blocked = CheckedPublisher(publish, gate)
    with pytest.raises(HandStop):
        blocked.publish("pre-stop trajectory")
    gate.wait_for_hand_clear(before)
    # The two stale wrist stamps and pre-stop frames did not supply a count.
    assert elapsed >= 1320 and emitted_pairs
    assert gate.revision == 1
    publish.publish.assert_not_called()
    node.ready.assert_called_once()
    node.pump = lambda _: None
    blocked.publish("newly checked trajectory")
    publish.publish.assert_called_once_with("newly checked trajectory")


@pytest.mark.parametrize("fault", ("stale-camera", "foreign-peer", "observer-drift"))
def test_fixed_hand_pause_cannot_resume_with_uncertain_state(monkeypatch, fault):
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fixed_motion import Interlock

    now = time.time_ns()
    monkeypatch.setattr(time, "time_ns", lambda: now)
    node = SimpleNamespace(stage="approach", direct_peer=b"robot", pump=Mock(), ready=Mock(),
                           state=lambda: (now, (.03,) + (0.,)*13 + (.026,), (0.,)*15),
                           create_subscription=Mock())
    gate = Interlock(node, "accepted", resume_approach=True)
    gate.peer = lambda: b"viewer"
    gate.stop.active = True
    packet = dict(session="b"*32, stamp_ns=now-3000, stop=True, condition="hand",
                  clear_pair_ns=None, profile_sha256="accepted")
    gate.receive_heartbeat(SimpleNamespace(data=json.dumps(packet)))
    if fault == "foreign-peer":
        gate.peer = lambda: b"other_viewer"
    elif fault == "stale-camera":
        gate.receive_heartbeat(SimpleNamespace(data=json.dumps(dict(packet, stamp_ns=now-1000, condition="fault"))))
    with pytest.raises(HandStop):
        gate.wait_for_hand_clear((0.,)*14 + (.026,))
    assert gate.stop.latched and gate.revision == 0
    node.ready.assert_not_called()


@pytest.mark.parametrize("loaded", (False, True))
def test_together_revalidates_only_the_unfinished_empty_approach_after_the_hand_stop(loaded):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fixed_motion import Drive

    start = (0.,)*14 + (.026,)
    first_goal = (*start[:7], .05, *start[8:])
    second_goal = (*start[:7], .10, *start[8:])
    settled = (*start[:7], .06, *start[8:])
    pose, begins, goal_attempts = start, [], []
    drive = Drive.__new__(Drive)
    drive.resume_approach = True
    drive.placed = False
    drive.node = SimpleNamespace(stage="ready")
    drive.player = SimpleNamespace(command=start, grip=object() if loaded else None, scene_resumes=0)

    def clear(initial):
        assert initial == start
        drive.interlock.revision += 1

    def validate(points, phase, **_):
        begins.append(tuple(next(iter(points))))
        assert phase == "approach"

    def span(side, begin, goal):
        nonlocal pose
        assert side == "right" and begin == pose
        goal_attempts.append(goal)
        if len(goal_attempts) == 2:
            pose = settled
            raise HandStop("hand in the work area")
        pose = goal

    drive.interlock = SimpleNamespace(revision=0, wait_for_hand_clear=Mock(side_effect=clear))
    drive.validate = validate
    drive.span = span
    drive.poll = lambda: (pose, (0.,)*15)
    if loaded:
        with pytest.raises(HandStop):
            drive.arm("right", [first_goal, second_goal], "approach", loaded=True)
        drive.interlock.wait_for_hand_clear.assert_not_called()
        assert len(begins) == 1
    else:
        assert drive.arm("right", [first_goal, second_goal], "approach") is True
        assert begins == [start, settled]
        assert goal_attempts == [first_goal, second_goal, second_goal]
        assert drive.player.scene_resumes == 1


def test_resumed_empty_approach_holds_before_gripping():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fixed_motion import Drive

    drive = Drive.__new__(Drive)
    drive.require_park, drive.left, drive.opening = Mock(), Mock(), Mock()
    drive.config = SimpleNamespace(open_m=.03)
    drive.left_name, drive.placed = "observe", False
    drive.player = SimpleNamespace(close_at_pickup=Mock())
    drive.follow_right = Mock(return_value=True)
    with pytest.raises(HandStop, match="pouch alignment"):
        drive.run()
    drive.follow_right.assert_called_once_with("approach")
    drive.player.close_at_pickup.assert_not_called()


@pytest.mark.parametrize("resume_approach", (False, True))
def test_ros_humble_stop_and_heartbeat_in_isolated_domain(resume_approach):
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
        gate = Interlock(drive, "expected", resume_approach=resume_approach)
        command = CheckedPublisher(publisher, gate)
        writer = viewer.create_publisher(Bool, STOP_TOPIC,
                                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        heartbeat = viewer.create_publisher(String, HEARTBEAT_TOPIC, 8)
        deadline = time.monotonic() + 3.
        while not gate.peer() and time.monotonic() < deadline:
            spin_for(.03)
        assert gate.peer()
        def clear(profile_digest):
            now = time.time_ns()
            heartbeat.publish(String(data=json.dumps(dict(session="f"*32, stamp_ns=now, stop=False,
                                                           condition="clear", clear_pair_ns=[now-100, now-50],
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

    def attempt(self, side, begin, command, *, settle_at=None, arm_speed=.035):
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


@pytest.mark.parametrize("scale, fault", [(0., None), (.6, None), (.6, "stalled"), (.6, "owner"), (.6, "stale")])
def test_observer_corrects_the_supported_december_13_endpoint(monkeypatch, scale, fault):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import numpy as np
    from fixed_isaac_motion import RecordedDrive
    from fixed_motion import FixedSpanLag, FixedWaypointLag, PARK_TOL
    from route import ARM, CONTROLLER
    from test_tracking import Plant

    # First settled left_observe plateau. The plant represents only this local load.
    goal = np.array([.556565, -.619119, .23105, .798648, .269233, -.363214, -.287012])
    measured = np.array([.5182345, -.5323491, .2317464, .7734417, .2630274, -.3416114, -.2374685])
    raw_gravity = np.array([2.01943, -3.89783, -.91037, .57843, -.05810, .05018, -.19487])
    bias = goal - measured - np.clip(scale * raw_gravity, -2., 2.) / [80, 50, 50, 60, 10, 15, 10]
    goal = tuple(np.r_[goal, np.zeros(7), .0225])
    start = tuple(np.r_[np.asarray(goal[:7]) - bias, goal[7:]])
    node = Plant(start, np.r_[bias, np.zeros(8)])
    node.stage, node.clock.t = "left_observe", 10.
    node.frozen = fault == "stalled"
    node.get_publishers_info_by_topic = Mock(return_value=["controller"])
    node.direct_endpoint = Mock(side_effect=RuntimeError("changed controller owner") if fault == "owner" else None)
    node.controller_states = {}
    drive = RecordedDrive.__new__(RecordedDrive)
    drive.node, drive.config = node, NS(limits=node.limits)
    drive.player = NS(command=start, scene_resumes=0, arm={})
    drive.interlock = NS(revision=0)
    drive.validate_arm_path = Mock()
    send = node.create_publisher(None, None, None).publish
    origins = set()

    def publish(msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp not in origins:
            # The first reference of every new trajectory keeps the supporting torque.
            assert msg.points[0].positions == pytest.approx(node.source[:7], abs=1e-6)
            origins.add(stamp)
        send(msg)

    def poll():
        now = node.clock.now().nanoseconds
        sec, ns = divmod(now - (300_000_000 if fault == "stale" else 0), 10**9)
        # Deliberately reorder the state message.
        state = NS(header=NS(stamp=NS(sec=sec, nanosec=ns)), joint_names=ARM["left"][::-1],
                   reference=NS(positions=node.source[:7][::-1], velocities=[0.] * 7),
                   feedback=NS(positions=node.q[:7][::-1]))
        node.controller_states[CONTROLLER["left"]] = [(node.clock.t, state)]
        drive.player.feedback_stamp = now
        return tuple(node.q), tuple(node.v)

    monkeypatch.setattr(time, "monotonic", lambda: node.clock.t)
    drive.poll = poll
    drive.player.arm["left"] = NS(publish=publish)
    if fault in ("owner", "stale"):
        with pytest.raises(RuntimeError, match="changed controller|stale"):
            drive.span("left", start, goal)
        assert not origins
    elif scale == 0. or fault == "stalled":
        with pytest.raises((FixedSpanLag, FixedWaypointLag)):
            drive.span("left", start, goal)
    else:
        assert drive.span("left", start, goal)
        assert max(abs(node.q - goal)) <= PARK_TOL
        assert 2 <= len(origins) <= 4
        assert drive.validate_arm_path.call_count >= len(origins)


def test_observer_only_runs_the_left_phase_and_monitors_the_stationary_devices(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from fixed_isaac_motion import RecordedDrive
    from motion import Player
    from route import LEFT_FINGER

    rest = (0.,) * 14 + (.0225,)
    target = (.01,) + (0.,) * 6
    msg = NS(name=[LEFT_FINGER], position=[.02])
    node = NS(mock=True, control_namespace="/openarm_dev_lab", create_publisher=Mock(),
              xml='<robot name="test"><link name="world"/></robot>', last=(0., msg))
    config = NS(default_left="rest", phases={"left_observe": ("left", [target, (.2,)*7])})
    drive = RecordedDrive(node, config, None, NS(revision=0), rest, arm_sides=("left",))
    topics = [call.args[1] for call in node.create_publisher.call_args_list]
    assert [t for t in topics if t.endswith(("/joint_trajectory", "/commands"))] == [
        "/openarm_dev_lab/left_joint_trajectory_controller/joint_trajectory"]
    pose = list(rest)
    monkeypatch.setattr(Player, "monitor", lambda self: (tuple(pose), (0.,)*15))
    drive.move = Mock(side_effect=lambda *args: pose.__setitem__(slice(7), target))
    drive.endpoint = Mock()
    drive.execute_observer(1)
    drive.move.assert_called_once_with("left", [target], "left_observe")
    drive.endpoint.assert_called_once_with((*target, *rest[7:]), finger=True)
    msg.position[0] += .004
    with pytest.raises(RuntimeError, match="gripper moved"):
        drive.poll()
    msg.position[0] = .02
    pose[8] += .025
    with pytest.raises(RuntimeError, match="Right arm"):
        drive.poll()


def test_fast_replay_revalidates_from_measured_hold_at_the_base_rate():
    from types import SimpleNamespace

    from fixed_isaac_motion import RecordedDrive
    from fixed_motion import FixedSpanLag

    drive = RecordedDrive.__new__(RecordedDrive)
    drive.node = SimpleNamespace(stage="startup")
    drive.interlock = SimpleNamespace(revision=0)
    drive.player = SimpleNamespace(grip=None, command=None)
    drive.placed = False
    drive.arm_rate = 5.
    initial = (0.,) * 14 + (.020,)
    held = (.075, *initial[1:])
    pose, checked, attempts = initial, [], []
    drive.poll = lambda: (pose, (0.,) * 15)

    def validate(points, phase):
        assert phase == "left_observe"
        checked.append(points[0])

    def attempt(side, start, goal):
        nonlocal pose
        attempts.append((drive.arm_rate, start))
        assert side == "left" and start == checked[-1]
        if drive.arm_rate == 5.:
            raise FixedSpanLag("bounded tracking lead")
        pose = goal
        return False

    def hold():
        nonlocal pose
        pose = held
        return True

    drive.validate_arm_path = validate
    drive.span = attempt
    drive.wait_buffered_hold = hold
    drive.move("left", [(.20,) + (0.,) * 6], "left_observe")
    assert attempts == [(5., initial), (1., held)]
