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
