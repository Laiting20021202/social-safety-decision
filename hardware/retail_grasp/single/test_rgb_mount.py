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
