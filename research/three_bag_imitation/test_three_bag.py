from pathlib import Path
import json
import hashlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from assessment import placement, posture, receiving_clear
from rollout import SIZE, Target, grip_pose, targets
from export_native import compact
from qualify import summarize, verify_nominal_grip

CONFIG = Path(__file__).with_name("qualification.json")


def test_open_finger_return_keeps_endpoints_and_clears_torso():
    from empty_return import gaps, protect
    class CartesianArm:
        def fk(self,q):
            pose = np.eye(4)
            pose[:3,3] = q[:3]
            return pose
        def ik(self,xyz,rotation,seed):
            return np.r_[xyz,seed[3:]]
    arm = CartesianArm()
    path = np.zeros((21,7))
    u = np.linspace(0.,1.,21)
    path[:,:3] = np.column_stack([.17-.10*np.sin(np.pi*u)**2,-.19+.06*np.sin(np.pi*u)**2,.35+0.*u])
    assert min(max(gaps(arm.fk(q))) for q in path)<0.
    fixed = protect(arm,path,.014)
    np.testing.assert_allclose(fixed[[0,-1]],path[[0,-1]])
    assert min(max(gaps(arm.fk(q))) for q in fixed)>=.014
    with pytest.raises(ValueError,match='endpoint'):
        protect(arm,path[10:],.014)


def test_field_release_weights_reproduce_from_development_transfers():
    from release_calibration import calibrate
    root = Path(__file__).resolve().parents[2] / 'results/three_bag_imitation'
    samples = json.loads((root/'field-release-samples.json').read_text())['transfers']
    actual = calibrate([(s['seed'],np.array(s['hover_features']),s['row_drift_mm']) for s in samples])
    exported = json.loads((root/'field-release-ridge.json').read_text())
    for key,value in exported.items():
        if isinstance(value,str):
            assert value == actual[key]
        else:
            np.testing.assert_allclose(value,actual[key],rtol=1e-9,atol=1e-9)
    study=json.loads(Path(__file__).with_name('field-study.json').read_text())
    for key in ('paired_seeds','centered_validation_seeds','seam_validation_seeds','return_validation_seeds'):
        assert set(actual['simulation_training_seeds']).isdisjoint(study[key])


def test_one_feeder_and_square_depth_lane():
    f = dict(board_x_m=0.368, deck_z_m=0.127, pickup_center_m=[0.048, -0.243, 0.096])
    feed, shelf = targets(f, np.zeros((3, 3)))
    for item, slot in zip(feed, shelf):
        np.testing.assert_allclose(item.centre, feed[0].centre)
        assert abs(item.rotation[2, 2]) < 0.01
        assert item.rotation[0, 0] > 0.98
        assert slot.centre[1] == shelf[0].centre[1]
        assert abs(slot.rotation[1, 0]) < 1e-9
    assert np.all(np.diff([s.centre[0] for s in shelf]) < 0)
    assert not receiving_clear(shelf[0].centre, feed[0].centre, [feed[0].centre])
    assert not receiving_clear(feed[0].centre, feed[0].centre, [shelf[0].centre])
    assert receiving_clear(shelf[0].centre, feed[0].centre, [shelf[0].centre])


def test_deep_grasp_tracks_the_printed_bottom_after_rotating_the_packet():
    for rot in (np.eye(3), Rotation.from_euler("zx", [19, -90], degrees=True).as_matrix()):
        target = Target(np.array([.05, -.22, .10]), rot)
        pinch, _ = grip_pose(target)
        in_packet = rot.T @ (pinch - target.centre)
        assert SIZE[2] / 2 + in_packet[2] == pytest.approx(.058)
        assert SIZE[1] / 2 - abs(in_packet[1]) == pytest.approx(.041)


def test_native_export_preserves_a_reversal_inside_one_joint_space_chord():
    samples = [[0., 0.], [.4, .2], [.8, .4], [.4, .2], [1., .5]]
    assert compact(samples) == [samples[0], *samples[2:]]


def test_alignment_load_and_released_stability_are_independent():
    lim = json.loads(CONFIG.read_text())["success"]
    tilt = Rotation.from_euler("y", 22, degrees=True).as_matrix()
    pts = np.linspace(-0.072, 0.072, 7)[:, None] * tilt[:, 2]
    pose = posture(pts, np.repeat(tilt[None], 7, axis=0))
    assert abs(pose["face_yaw_deg"]) < 1e-8
    assert pose["backward_lean_deg"] == pytest.approx(22)
    args = (
        lim,
        np.array([0.33, -0.135, 0.205]),
        pose,
        0.127,
        0.127,
        -0.135,
        0.12,
        18,
        0.0001,
    )
    assert all(
        placement(
            *args, {"deck": 10, "rear": 10}, {"deck": 0.46, "rear": 0.09}
        ).values()
    )
    assert not placement(*args, {"deck": 10, "rear": 9}, {"deck": 0.46, "rear": 0.09})[
        "rear_load"
    ]
    assert not placement(*args, {"deck": 10, "rear": 10}, {"deck": 0.46, "rear": 0.0})[
        "rear_load"
    ]
    yaw = Rotation.from_euler("z", 24, degrees=True).as_matrix() @ tilt
    facing = posture(pts, np.repeat(yaw[None], 7, axis=0))
    assert not placement(
        *(args[:2] + (facing,) + args[3:]),
        {"deck": 10, "rear": 10},
        {"deck": 0.46, "rear": 0.09},
    )["facing"]


def test_qualification_reports_failures_and_rejects_missing_scenes(tmp_path):
    conf = tmp_path / "protocol.json"
    conf.write_text(json.dumps(dict(development_seeds=[1], qualification_seeds=[2, 3])))
    digest = hashlib.sha256(conf.read_bytes()).hexdigest()
    inputs = dict(
        rollout_sha256=hashlib.sha256(Path(__file__).with_name("rollout.py").read_bytes()).hexdigest(),
        policy_sha256=digest, release_calibration_sha256=digest, limits_sha256=digest
    )
    (tmp_path / "seed-2.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                seed=2,
                passed=False,
                bag_results=[],
                failure_reason="out of reach",
            )
        )
    )
    with pytest.raises(ValueError, match="seed 3"):
        summarize(conf, [tmp_path], conf, conf)
    (tmp_path / "seed-3.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                seed=3,
                passed=False,
                bag_results=[],
                failure_reason="empty grip",
            )
        )
    )
    report = summarize(conf, [tmp_path], conf, conf)
    assert report["episodes_passed"] == 0 and report["packets_requested"] == 6


def test_saved_release_calibration_matches_training_data():
    from release_calibration import calibrate

    root = Path(__file__).resolve().parents[2] / "results/three_bag_imitation"
    weights = json.loads((root / "release-calibration.json").read_text())
    observations = json.loads((root / "release-samples.json").read_text())["transfers"]
    rows = [
        (r["seed"], np.array(r["hover_features"]), r["row_drift_mm"])
        for r in observations
    ]
    trained = calibrate(rows)
    assert trained["selected"] == weights["selected"]
    for key, value in trained.items():
        if isinstance(value, str):
            continue
        np.testing.assert_allclose(value, weights[key], rtol=1e-9, atol=1e-9)
    assert not (
        set(weights["simulation_training_seeds"])
        & set(json.loads(CONFIG.read_text())["qualification_seeds"])
    )


def test_fault_injections_and_obsolete_feedback_cannot_supply_nominal_exports():
    verify_nominal_grip({"inputs": {"policy_sha256": "legacy"}})
    for condition, policy in (("combined", "adaptive"), ("nominal", "reference")):
        with pytest.raises(ValueError, match="undisturbed"):
            verify_nominal_grip({"inputs": {}, "condition": condition, "grip_policy": policy})
    with pytest.raises(ValueError, match="fingerprint differs"):
        verify_nominal_grip({"inputs": {}, "condition": "nominal", "grip_policy": "adaptive"})
