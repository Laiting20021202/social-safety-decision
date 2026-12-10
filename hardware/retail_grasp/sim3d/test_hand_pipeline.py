"""Regression for sharing perception without granting motion on invalid input."""

from sim3d.hand_pipeline import HandPipeline, live_decision


def test_no_geometry_or_timed_path_holds():
    pipeline = HandPipeline()
    result, labels = pipeline.decide([], None, ([], []))
    assert result == {
        "action": "hold",
        "reason": "Missing calibrated cameras or exposure-matched joints",
    }
    assert labels is None
    result, labels = pipeline.decide([], {"processed": True}, ([], []))
    assert result["action"] == "hold"
    assert result["reason"] == "Missing a checked timed route"
    assert labels is None


def test_live_age_never_grants_an_expired_action():
    accepted = {"action": "reroute", "path": [[0], [1]], "resumed": True}
    assert live_decision(accepted, 450) == accepted
    for age in (-1, 451, None, float("nan")):
        verdict = live_decision(accepted, age)
        assert verdict["action"] == "hold"
        assert verdict["resumed"] is False
        assert verdict["clock_hold"]


def test_hardware_prompt_is_only_human_hand():
    from unittest.mock import Mock
    from sim3d.semantic import PROFILES
    pipeline = HandPipeline(hand_only=True)
    assert PROFILES[pipeline.profile] == ("human hand",)
    pipeline.semantic = Mock()
    pipeline.semantic.infer.return_value = {"views": [
        {"concept_masks": {"human hand": i}} for i in (1, 2)
    ]}
    _, _, hands, pouch = pipeline.infer(["chest", "wrist"])
    pipeline.semantic.infer.assert_called_once_with(["chest", "wrist"], profile="hand_only")
    assert hands == (1, 2) and pouch is None
