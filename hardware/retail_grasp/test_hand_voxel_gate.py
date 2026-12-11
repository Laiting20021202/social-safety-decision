import numpy as np

from active.hand_stop import FRESH_NS, Guard
from active.hand_voxel_gate import current_geometry, DISPLAY_OBSERVATION_NS, follow_preview, metric_boxes


class Sweep:
    sent_time = 1.

    def metric_hit(self, boxes, pose, *, remaining=False):
        assert remaining
        return "pouch" if boxes[0][0] < 300 else None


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
