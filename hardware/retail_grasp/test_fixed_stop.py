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
