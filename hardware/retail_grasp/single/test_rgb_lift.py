"""The RGB left rehearsal has neither a right-arm stage nor motion authority."""

import pytest
from rgb_lift import check

from route import ARM


def test_lift_rejects_mismatched_start_and_right_stages():
    req = {"joints": dict.fromkeys(ARM["left"], 0.0)}
    plan = {
        "motion_authority": False,
        "stages": ["left_view", "observe_again"],
        "observation_after_lift_required": True,
        "left_view": {"path": [[0.0] * 7, [0.1] * 7], "validated_samples": 51},
    }
    check(req, plan)
    for key, value in (
        ("motion_authority", True),
        ("right_transfer", {}),
        ("assisted_pickup", {}),
    ):
        with pytest.raises(ValueError):
            check(req, {**plan, key: value})
    plan["left_view"]["path"][0][0] = 0.2
    with pytest.raises(ValueError):
        check(req, plan)
