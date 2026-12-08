"""Mount input contracts. Never access ROS or drive interfaces."""

import pytest
from rgb_mount import estimate
from station import acquire


def test_mount_cannot_use_incomplete_or_mixed_capture_sets():
    with pytest.raises(ValueError, match="0/6"):
        estimate([])
    with pytest.raises(ValueError, match="5/6"):
        estimate([{}] * 5)
    with pytest.raises(ValueError, match="URDF"):
        estimate([{"digest": i} for i in range(6)])


def test_survey_rejects_wrong_capture_modes_before_ssh(tmp_path):
    for params in ({"baseline": True}, {"chest_only": True}, {"supported_start": True}):
        with pytest.raises(ValueError, match="mount survey"):
            acquire(tmp_path, True, 2, mount_rgb=True, **params)
    with pytest.raises(ValueError, match="mount survey"):
        acquire(tmp_path, False, 2, mount_rgb=True)


def test_seek_requires_consecutive_stable_views_after_missing_overlap():
    import numpy as np
    from mount_search import Selection
    from scipy.spatial.transform import Rotation

    select = Selection([])
    ray = np.array([0, 0, 1])
    first = (np.eye(3), ray)
    moved = (Rotation.from_euler("x", 12, degrees=True).as_matrix(), ray)
    assert not select.update(None)
    assert not select.update(first)
    assert not select.update(first)
    assert not select.update(None)
    assert not select.update(first)
    assert not select.update(moved)
    assert not select.update(moved)
    assert select.update(moved)


def test_seek_rejects_same_view_and_single_axis():
    from mount_search import novel
    from scipy.spatial.transform import Rotation

    rotations = Rotation.from_euler("x", [0, 10, 20, 30], degrees=True).as_matrix()
    assert not novel(rotations[0], rotations[:1])
    assert not novel(rotations[3], rotations[:3])
    assert novel(Rotation.from_euler("y", 18, degrees=True).as_matrix(), rotations[:3])


def test_seek_timeout_never_requests_encoders(monkeypatch, tmp_path):
    import rgb_mount

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["mount-rgb", "--seek", "2", "--collect"])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "SURVEY")
    monkeypatch.setattr(rgb_mount, "seek", lambda *args: False)
    monkeypatch.setattr(
        rgb_mount.station, "acquire", lambda *a, **kw: pytest.fail("encoder query")
    )
    assert rgb_mount.main() == 2
    assert not list(tmp_path.rglob("mount*.json"))


def test_raised_record_needs_stationary_bracket_and_raw_rgb():
    import base64
    import numpy as np
    from capture import CAMERAS
    from raised_rgb import capture

    def frame(t):
        views = [
            dict(
                topic_camera=name,
                serial=serial,
                stamp_ns=t,
                info_stamp_ns=t,
                K=np.eye(3).ravel().tolist(),
                D=[0.0] * 5,
                size=[640, 360],
                frame_id=name + "_color_optical_frame",
                distortion_model="plumb_bob",
                jpeg_b64=base64.b64encode(b"raw").decode(),
            )
            for name, serial in CAMERAS.items()
        ]
        return dict(
            views=views,
            joints=[[t - 100, [0.0] * 16], [t + 100, [0.0] * 16]],
            nuc_now_ns=t + 500,
        )

    rows = [frame(10**12 + i * 100000000) for i in range(5)]
    data = capture(rows)
    assert not any(k.endswith("_depth") for k in data)
    assert data["before"][0, 0] < data["camera1_stamps"][0] < data["after"][0, 0]
    rows[-1]["joints"][1][1][2] = 0.02
    with pytest.raises(ValueError, match="Moving"):
        capture(rows)
    rows[-1]["joints"] = None
    with pytest.raises(ValueError, match="Missing"):
        capture(rows)


def test_incomplete_survey_never_installs_mount(tmp_path, monkeypatch):
    import rgb_mount

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["mount-rgb", "--finish", str(tmp_path)])
    with pytest.raises(ValueError, match="0/6"):
        rgb_mount.main()
    assert not list(tmp_path.rglob("survey-mount.json"))


def test_rotation_basis_uses_a_common_training_reference():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from rgb_mount import rotation_basis
    hands = Rotation.from_rotvec([[0, 0, 0], [.25, 0, 0], [-.25, 0, 0],
                                  [0, .14, 0]]).as_matrix()
    base = Rotation.from_euler("z", .8).as_matrix()
    cameras = base.T @ hands
    np.testing.assert_allclose(rotation_basis(hands, cameras), base, atol=1e-8)
    with pytest.raises(ValueError, match="two axes"):
        rotation_basis(hands[:3], cameras[:3])


def test_duplicate_wrist_pose_needs_both_translation_and_rotation_close():
    import numpy as np
    from geometry import same_wrist_pose
    from scipy.spatial.transform import Rotation
    h = np.eye(4)
    other = h.copy()
    other[0, 3] = .01
    assert same_wrist_pose(h, other)
    other[:3, :3] = Rotation.from_euler("x", .15).as_matrix()
    assert not same_wrist_pose(h, other)


def bundle_rows():
    import numpy as np
    from fk_bundle import transform
    rng = np.random.default_rng(570)
    k = np.array([[450., 0, 320], [0, 450, 180], [0, 0, 1]])
    world = rng.uniform([-.105, -.11, .52], [.105, .11, .81], (120, 3))
    chest = transform(np.array([.03, -.01, .01, .01, 0., .015]))
    wrist = transform(np.array([-.04, .02, .02, .03, -.02, 0.]))

    def pixels(t):
        p = (world - t[:3, 3]) @ t[:3, :3] @ k.T
        return p[:, :2] / p[:, 2:]

    rows = []
    for i in range(8):
        h = transform(np.r_[rng.uniform(-.18, .18, 3), [.09, .02, .01] + rng.uniform(-.025, .025, 3)])
        rel = np.linalg.inv(chest) @ h @ wrist
        rows.append(dict(h=h, a=pixels(chest), b=pixels(h @ wrist), k=k, ks=k,
                         r=rel[:3, :3], d=rel[:3, 3] / np.linalg.norm(rel[:3, 3]),
                         hw=(360, 640), stamp=i, folder=str(i), digest='test'))
    return rows, chest, wrist


def test_fk_bundle_recovers_both_mounts_and_checks_unseen_pose():
    import numpy as np
    from fk_bundle import fit, transform
    from rgb_mount import verify_metric
    rows, chest, wrist = bundle_rows()
    delta = transform(np.array([.01, -.01, .005, .003, -.002, .002]))
    b, w, stats = fit(rows[:-2], chest @ delta, wrist @ delta)
    np.testing.assert_allclose(b, chest, atol=1e-6)
    np.testing.assert_allclose(w, wrist, atol=1e-6)
    assert stats["observations"] == 720
    candidate = estimate(rows)
    assert max(verify_metric(rows, candidate)["errors_mm"]) < .01
    rows[-1]["b"][:, 1] += 24
    with pytest.raises(ValueError, match="reprojections"):
        estimate(rows)


def test_fk_bundle_rejects_missing_cross_view_tracks():
    from fk_bundle import fit
    rows, chest, wrist = bundle_rows()
    for i, row in enumerate(rows):
        row["a"] += i * 1000
    with pytest.raises(ValueError, match="shared RGB"):
        fit(rows[:-2], chest, wrist)


def test_balanced_relative_fit_excludes_holdouts_and_needs_wrist_coverage():
    from itertools import combinations
    import numpy as np
    from relative_rgb import refine
    from fk_bundle import transform
    rows, chest, wrist = bundle_rows()
    train = rows[:-2]
    pairs = [(i, j, train[i]["b"], train[j]["b"])
             for i, j in combinations(range(len(train)), 2)]
    rows[-1]["b"] += 1000
    delta = transform(np.array([.01, -.01, .005, .003, -.002, .002]))
    b, w = refine(train, chest @ delta, wrist @ delta, pairs)
    np.testing.assert_allclose(b, chest, atol=1e-6)
    np.testing.assert_allclose(w, wrist, atol=1e-6)
    with pytest.raises(ValueError, match="coverage"):
        refine(train, chest, wrist, pairs[:1])


def test_hardware_timing_gate_rejects_late_and_resets_warmup(tmp_path):
    import json
    from unittest.mock import Mock, patch
    import hand_geometry
    path = tmp_path / "mount.json"
    path.write_text(json.dumps(dict(method="rgb_fk_multiview_pnp", captures=list("abcdef"))))
    for late in (True, False):
        pipeline = Mock()
        pipeline.infer.return_value = (None, None, None, None)
        times = [0, 700000000, 1000000000, 1450000000 + int(late), 2000000000,
                 2200000000, 3000000000, 3300000000]
        with patch.object(hand_geometry, "calibrated", return_value="checked"), \
             patch.object(hand_geometry, "archive", return_value=([], [])), \
             patch.object(hand_geometry, "evidence", return_value={"processed": True}), \
             patch.object(hand_geometry.time, "monotonic_ns", side_effect=times):
            if late:
                with pytest.raises(RuntimeError, match="450 ms"):
                    hand_geometry.qualify(pipeline, path, tmp_path)
                assert pipeline.infer.call_count == 2
            else:
                assert hand_geometry.qualify(pipeline, path, tmp_path) == "checked"
                assert pipeline.infer.call_count == 4
                pipeline.temporal.reset.assert_called_once_with("archive_to_live")
                assert pipeline.policy.hands == [] and pipeline.policy.stamp is None


def test_wrist_map_uses_query_wrist_only_and_recovers_known_pose(monkeypatch):
    import numpy as np
    import wrist_map
    rows, _, hand = bundle_rows()
    train, query = rows[:-2], rows[-1]
    desc = np.random.default_rng(3).normal(size=(120, 32)).astype("f4")
    monkeypatch.setattr(wrist_map, "image_features", lambda r: (r["b"], desc))
    refs = wrist_map.reference_map(train, hand)
    query.pop("a")
    shifted = hand.copy()
    shifted[0, 3] += .004
    recovered, stats = wrist_map.localize(query, refs, shifted)
    np.testing.assert_allclose(recovered, hand, atol=1e-5)
    assert stats["correction_mm"] == pytest.approx(4, abs=.01)
    with pytest.raises(ValueError, match="Insufficient"):
        wrist_map.localize(query, [], shifted)
