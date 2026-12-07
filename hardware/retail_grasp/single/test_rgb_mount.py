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
