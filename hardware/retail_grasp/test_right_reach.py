import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from fixed_stop import FRESH_NS
from right_reach import CameraGate, Reach, ReachPause


def new_pair(gate, t):
    gate.observe("camera1", t, False, t+100)
    gate.observe("fixed_left", t+100, False, t+100)


@pytest.mark.parametrize("eye", ("camera1", "fixed_left"))
def test_unpaired_detection_interrupts_until_both_eyes_clear_after_rest(eye):
    g = CameraGate()
    base = time.time_ns()-180_000_000
    for i in range(3):
        new_pair(g, base+i*10_000_000)
    assert g.rearm(base-1, time.time_ns())
    g.check()
    hand = base+40_000_000
    g.observe(eye, hand, True, hand+100)
    with pytest.raises(ReachPause):
        g.check()
    rest = hand+20_000_000
    for i in range(1, 4):
        g.observe("camera1", rest+i*10_000_000, False, rest+i*10_000_000)
    assert not g.rearm(rest, time.time_ns())
    for i in range(4, 7):
        new_pair(g, rest+i*10_000_000)
    with pytest.raises(ReachPause):
        g.check()
    assert g.rearm(rest, time.time_ns())
    g.check()


def test_expired_images_and_relay_loss_cannot_clear():
    g = CameraGate()
    t = time.time_ns()-2*FRESH_NS
    for i in range(3):
        new_pair(g, t+i*1000)
    assert not g.rearm(t-1, time.time_ns())
    g.failure = "Real camera disconnected"
    with pytest.raises(RuntimeError, match="disconnected"):
        g.check()


def test_interrupted_moveit_answer_is_drained_before_replanning():
    d = Reach.__new__(Reach)
    d.node = SimpleNamespace(pump=Mock())
    d.poll = Mock(side_effect=ReachPause("hand"))
    done = []

    def request(cmd, poll):
        poll()
        done.append(cmd["phase"])
        return {"checked": len(cmd["points"])}

    d.planner = SimpleNamespace(request=request)
    with pytest.raises(ReachPause):
        d.validate(np.zeros((2, 15)), "right_reach_out")
    assert done == ["right_reach_out"]


def test_new_reach_publishes_only_to_right_trajectory():
    from motion import Player
    node = Mock(mock=False, ros_only=True, control_namespace="/openarm_dev_lab")
    node.create_publisher = Mock()
    player = Player(node, (0.,)*15, arm_sides=("right",), command_gripper=False)
    assert list(player.arm) == ["right"] and player.finger is None
    assert [call.args[1] for call in node.create_publisher.call_args_list] == [
        "/openarm_dev_lab/right_joint_trajectory_controller/joint_trajectory"]


def test_recover_only_own_stationary_finite_hold():
    from native import matches_previous_right_hold
    from route import JOINTS

    names = list(JOINTS[7:14])
    peer = bytes.fromhex("010f6571000be66400000000")
    prior = dict(names=names, peer=peer.hex(), measured=[.17]*7, reference=[.23]*7)
    ref = SimpleNamespace(positions=[.18]*7, velocities=[0.]*7)
    msg = SimpleNamespace(joint_names=names, reference=ref)
    measured = dict.fromkeys(names, .15)
    rest = tuple(measured.get(n, 0.) for n in JOINTS)

    def matches(source=peer):
        return matches_previous_right_hold(prior, source, msg, measured, rest, [0.]*len(rest))

    assert matches()
    assert not matches(bytes(12))
    ref.positions = [.20]*7
    assert not matches()
    ref.positions = [.23]*7
    assert matches()
    ref.velocities[1] = .04
    assert not matches()
    ref.velocities[1] = 0.
    measured[names[2]] -= .01
    assert not matches()
