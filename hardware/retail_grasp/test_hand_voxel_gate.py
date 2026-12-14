import numpy as np
import pytest

from active.hand_stop import FRESH_NS, SERIALS, Guard, GuardedPublisher, LiftHold
from active.hand_voxel_gate import current_geometry, DISPLAY_OBSERVATION_NS, follow_preview, metric_boxes


class Sweep:
    sent_time = 1.

    def metric_hit(self, boxes, pose, *, remaining=False):
        assert remaining
        return "pouch" if boxes[0][0] < 300 else None

    def occupied_voxel_hit(self, boxes, points, pose):
        assert len(points)
        return self.metric_hit(boxes, pose, remaining=True)


@pytest.mark.parametrize("eye", ["hands", "wrist_boxes"])
def test_isaac_publisher_only_brakes_for_fresh_voxels_in_the_remaining_sweep(monkeypatch, eye):
    now = 2_000_000_000
    stamps = [now - 20, now - 20]
    monkeypatch.setattr("active.hand_stop.time.time_ns", lambda: now)
    row = dict(run="workstation", independent=True, veto=False, serials=SERIALS,
               camera_pair_valid=True, stamps=stamps, hands=[], wrist_boxes=[],
               wrist_shapes=[], unlocated_wrist=eye == "wrist_boxes")
    row[eye] = [[14, 16, 48, 48]]
    guard = Guard("workstation", read_pair=lambda: row)
    guard.voxel_gate = guard.voxel_only_stop = guard.grasp_test = True
    guard.auto_resume = guard.polling_transit = guard.stop_only = True
    guard.route, guard.pose = Sweep(), (0.,) * 15
    claimed = []
    guard.hand_status = lambda paused: claimed.append((paused, guard.voxel_decision))

    class Recorder:
        messages = []

        def publish(self, msg):
            self.messages.append(msg)

    rec = Recorder()
    pub = GuardedPublisher(guard, rec)
    box = [[[.23, .10, .20], [.26, .19, .27]]]
    packet = dict(stamps=stamps, unresolved=[[], []], boxes_m=box,
                  voxel_centers_m=[[.24, .13, .22]])
    cases = (
        {},
        dict(hand_voxels=dict(packet, unresolved=[[], [0]])),
        dict(hand_veto=dict(packet, stamps=[now - FRESH_NS - 1]*2)),
        dict(hand_voxels=dict(packet, boxes_m=[[[.4, .10, .20], [.49, .19, .27]]],
                              voxel_centers_m=[[.44, .14, .23]])),
    )
    for index, frame in enumerate(cases):
        row["hand_voxels"] = row["hand_veto"] = None
        row.update(frame)
        pub.publish(index)
        assert not guard.blocks_candidate(guard.route, guard.pose)
    assert rec.messages == list(range(4)) and not claimed

    row["hand_voxels"] = packet
    with pytest.raises(LiftHold):
        pub.publish("intersect")
    assert claimed == [(True, dict(source_ns=tuple(stamps), route_id=None, hit="pouch", decision_ns=now))]
    row["hand_voxels"] = None
    assert guard.blocks_candidate(guard.route, guard.pose)
    with pytest.raises(LiftHold):
        pub.publish("remain held while geometry is unavailable")

    guard.paused = guard.hand_stopped = False
    row["camera_pair_valid"] = False
    with pytest.raises(LiftHold):
        pub.publish("unhealthy cameras")
    assert len(claimed) == 1 and guard.gap_hold


def test_visible_outside_voxels_can_revalidate_an_isaac_hold():
    from active.hand_pause import Clearance

    guard = Guard("workstation", read_pair=lambda: None)
    guard.voxel_gate = guard.voxel_only_stop = guard.paused = guard.present = guard.voxel_hit = True
    guard.pose = (0.,) * 15
    window = Clearance(0, 0)
    for ms in (100, 210, 800, 1500, 1899, 1901):
        if ms == 800:
            guard.voxel_source = None
            assert not window.hand_clear_at_rest(guard, True, ms * 1_000_000 - 1, blocked=True)
        guard.voxel_source = (ms * 1_000_000,) * 2
        assert window.hand_clear_at_rest(guard, True, ms * 1_000_000, blocked=False) == (ms >= 1900)


def test_hand_gate_holds_unknown_and_keeps_visible_disjoint_hands_clear():
    guard = Guard("workstation", read_pair=lambda: None)
    guard.grasp_test = guard.auto_resume = guard.stop_only = guard.voxel_gate = True
    guard.route, guard.pose = Sweep(), (0.,) * 15
    now = 1_000_000_000
    stamps = [now - 20, now - 20]
    boxes = [[10, 10, 60, 80]]
    row = {"camera_pair_valid": True}
    guard.assess_voxel_hands(row, boxes, [], stamps, now)
    assert guard.present and guard.paused and guard.conflict

    row["hand_voxels"] = dict(stamps=stamps, unresolved=[[], []],
                             boxes_m=[[[.4, .10, .20], [.49, .19, .27]]])
    guard.assess_voxel_hands(row, boxes, [], stamps, now)
    assert guard.visible_clear(guard.route)
    assert not guard.blocks_candidate(guard.route, guard.pose)

    row["hand_voxels"]["boxes_m"] = [[[.23, .10, .20], [.26, .19, .27]]]
    guard.assess_voxel_hands(row, boxes, [], stamps, now)
    assert guard.conflict and guard.blocks_candidate(guard.route, guard.pose)

    guard.assess_voxel_hands({"camera_pair_valid": True}, [], [], stamps, now)
    assert not guard.present and not guard.conflict and guard.hand_metric is None
    guard.assess_voxel_hands({"camera_pair_valid": False}, [], [], stamps, now)
    assert guard.stale and guard.gap_hold


def test_disappearance_and_camera_expiration_invalidate_only_the_hand_packet():
    now = 1_000_000_000
    boxes = [[10, 10, 60, 80]]
    stamp = now - 20
    row = dict(camera_pair_valid=True, stamps=[stamp, stamp],
               hand_epoch=stamp, hands=boxes, wrist_boxes=[])
    packet = dict(stamps=[stamp, stamp], image_boxes=[boxes, []], hand_epoch=stamp)
    assert current_geometry(packet, row, now) is packet
    assert current_geometry(packet, {**row, "hands": []}, now) is None
    assert current_geometry(packet, row, stamp + FRESH_NS + 1) is None
    assert current_geometry(packet, {**row, "camera_pair_valid": False}, now) is None


def test_last_localized_preview_retains_only_the_same_visible_hand():
    stamp = 1_000_000_000
    now = stamp + FRESH_NS + 200_000_000
    box = [10, 10, 60, 80]
    packet = dict(stamps=[stamp, stamp], image_boxes=[[box], [box]], hand_epoch=stamp)
    row = dict(camera_pair_valid=True, stamps=[now-100, now-100],
               hand_epoch=stamp, hands=[box], wrist_boxes=[])
    assert current_geometry(packet, row, now) is None
    assert current_geometry(packet, row, now, preview=True) is packet
    assert current_geometry(packet, {**row, "hands": [], "hand_epoch": 0}, now, preview=True) is None
    assert current_geometry(packet, {**row, "hands": [[100, 100, 80, 80]]}, now, preview=True) is None
    assert current_geometry(packet, row, now + DISPLAY_OBSERVATION_NS + 100, preview=True) is None


def test_stationary_preview_bridges_a_worker_stall_without_reusing_evidence_for_motion():
    stamp, now = 1_000_000_000, 5_600_000_000
    box = [166, 31, 103, 93]
    packet = dict(stamps=[stamp, stamp], image_boxes=[[box], []], hand_epoch=stamp)
    row = dict(camera_pair_valid=True, stamps=[now-80, now-80],
               hand_epoch=stamp, hands=[[166, 33, 102, 92]], wrist_boxes=[])
    assert current_geometry(packet, row, now) is None
    assert current_geometry(packet, row, now, preview=True) is packet
    assert current_geometry(packet, {**row, "hands": [[186, 42, 100, 92]]}, now, preview=True) is None
    for gone in ({"camera_pair_valid": False}, {"hands": [], "hand_epoch": 0}):
        assert current_geometry(packet, {**row, **gone}, now, preview=True) is None


def test_preview_follows_fixed_eye_translation_without_granting_motion_clearance():
    palm = np.tile([160., 90.], (22, 1))
    palm[[0, 5, 9, 13, 17]] += [[3, -9], [-10, -2], [0, 5], [7, 5], [10, 1]]
    stamps = [100, 100]
    sample = dict(geometry_variant="completed_hand", preview_only=True, stamps=stamps,
                  chest_shapes=[palm.tolist()], boxes_m=[[[-.06, -.05, .45], [.06, .05, .55]]],
                  chest_K=[[500, 0, 320], [0, 500, 180], [0, 0, 1]],
                  base_from_chest=np.eye(4).tolist(), unresolved=[[], []])
    row = dict(hand_shapes=[(palm + [10, 0]).tolist()])
    tracked = follow_preview(sample, row, 600_000_100)
    assert tracked["stamps"] is stamps and tracked["display_followed"]
    np.testing.assert_allclose(np.array(tracked["boxes_m"])[0],
                               [[-.042, -.05, .45], [.082, .05, .55]], atol=1.e-6)
    assert metric_boxes(tracked, 150, stamps) is None
    assert follow_preview(sample, row, 1_800_000_100) is None


def test_delayed_voxels_are_only_a_veto_and_never_clear_a_hold():
    from active.hand_voxel_gate import VETO_NS
    guard = Guard("workstation", read_pair=lambda: None)
    guard.grasp_test = guard.auto_resume = guard.stop_only = guard.voxel_gate = True
    guard.route, guard.pose = Sweep(), (0.,) * 15
    events = []
    guard.voxel_report = lambda event, **r: events.append((event, r))
    now = 2_000_000_000
    image = [[9, 8, 45, 79]]
    origin = now - FRESH_NS - 1
    packet = dict(stamps=[origin]*2, unresolved=[[], []], image_boxes=[image, []],
                  hand_epoch=origin, boxes_m=[[[.12, .1, .1], [.2, .2, .2]]])
    row = dict(camera_pair_valid=True, stamps=[now]*2, hand_epoch=origin,
               hands=image, wrist_boxes=[])
    assert current_geometry(packet, row, now) is None
    assert current_geometry(packet, row, now, veto=True) is packet
    assert current_geometry(packet, dict(row, hand_epoch=now), now, veto=True) is None
    assert metric_boxes(dict(packet, preview_only=True), now, row["stamps"], veto=True) is None
    assert metric_boxes(packet, origin+VETO_NS+1, row["stamps"], veto=True) is None
    for x in (.12, .42):
        row["hand_veto"] = dict(packet, boxes_m=[[[x, .1, .1], [x+.08, .2, .2]]])
        guard.assess_voxel_hands(row, image, [], row["stamps"], now)
        assert guard.paused and guard.conflict and not guard.hand_metric
        assert guard.voxel_hit and guard.blocks_candidate(guard.route, guard.pose)
        assert not guard.visible_clear(guard.route)
    assert [ev["hit"] for _, ev in events] == ["pouch", None]
    assert all(ev["blocked"] and not ev["fresh"] for _, ev in events)


def test_real_sweep_rejects_oversize_rounding_before_collision_lookup():
    stamps = [1, 1]
    packet = dict(stamps=stamps, unresolved=[[], []], boxes_m=[[[.1001, .1, .1], [.36, .2, .2]]])
    assert metric_boxes(packet, 2, stamps) is None


def test_voxel_hold_filters_empty_pair_and_repeated_exposures():
    from active.hand_pause import Clearance
    g = Guard("workstation", read_pair=lambda: None)
    g.voxel_gate = g.paused = g.voxel_hit = True
    g.pose = (0.,)*15
    w = Clearance(0, 0)
    def check(ms, present=False):
        stamp = ms*1_000_000
        g.last = [stamp]*2
        g.present = present
        return w.hand_clear_at_rest(g, True, stamp, present)
    assert not check(100, True) and not check(210)
    assert not check(230, True) and not check(385)
    assert not check(385) and w.pairs == 1
    assert not check(510) and not check(650)
    assert not check(695) and w.pairs == 4
    assert all(not check(t) for t in range(800, 2001, 100))
    assert check(2050)


def test_unique_match_in_both_directions():
    from active.hand_voxel_gate import current_geometry
    a = [10, 10, 30, 30]
    b = [100, 100, 20, 20]
    origin = dict(stamps=[10, 10], hand_epoch=10, image_boxes=[[a, b], []])
    row = dict(stamps=[11, 11], hand_epoch=10, camera_pair_valid=True,
               hands=[a, a], wrist_boxes=[])
    assert current_geometry(origin, row, 12) is None
    assert current_geometry(origin, row, 12, veto=True) is None
    assert current_geometry(origin, dict(row, hands=[b, a]), 12) is origin


def test_3d_separation_cannot_hide_projected_hand_without_landmarks():
    from unittest.mock import Mock, patch
    from active.hand_stop import SERIALS
    now = 8_000_000_000
    stamps = [now-5, now-1]
    row = dict(run="workstation", serials=SERIALS, veto=False, independent=True,
               stamps=stamps, hands=[[50, 50, 12, 20]], wrist_shapes=[], wrist_boxes=[],
               wrist_view=None, camera_pair_valid=True,
               hand_voxels=dict(stamps=stamps, unresolved=[[], []],
                                boxes_m=[[[.4, .10, .20], [.49, .19, .27]]]))
    guard = Guard("workstation", read_pair=lambda: row)
    guard.grasp_test = guard.stop_only = guard.auto_resume = guard.voxel_gate = True
    guard.route, guard.pose = Sweep(), (0.,)*15
    guard.route.hand_intersection = Mock(return_value=("planned", "finger"))
    with patch("time.time_ns", return_value=now):
        guard.check()
    guard.route.hand_intersection.assert_called_once()
    assert guard.hand_metric and guard.conflict and guard.paused
