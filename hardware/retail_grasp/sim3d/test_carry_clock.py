"""Regression for the pinned Isaac profile loop, without importing Kit."""

from types import SimpleNamespace

import pytest
from sim3d.isaac import interruptible_carry

LOOP = b"""def study(self, name, duration, HZ):
                for k in range(1, round(HZ * duration) + 1):
                    self.checked(k)
                    if self.failed:
                        break
"""


@pytest.mark.parametrize(
    "stage,pending,failure,expected",
    [("carry", 2, 0, 2), ("carry", 2, 1, 1), ("carry", 0, 0, 10), ("open", 2, 0, 10)],
)
def test_yield_only_on_replacement(stage, pending, failure, expected):
    scope = {}
    exec(interruptible_carry(LOOP), scope)  # noqa: S102 - fixed test fixture above
    calls = []
    trial = SimpleNamespace(failed=False, carry_steps=lambda n: n, carry_duration=lambda x: x)

    def checked(k):
        calls.append(k)
        trial.failed = k == failure

    trial.checked = checked
    trial.carry_replaced = lambda: bool(pending and len(calls) == pending)
    scope["study"](trial, stage, 1, 10)
    assert calls == list(range(1, expected + 1))


def test_retimed_carry_continues_on_the_same_clock():
    scope = {}
    exec(interruptible_carry(LOOP), scope)  # noqa: S102 - fixed test fixture above
    calls = []
    trial = SimpleNamespace(failed=False, checked=calls.append, carry_replaced=lambda: False,
                            carry_steps=lambda n: 2*n, carry_duration=lambda old: 1.2 if len(calls) >= 6 else old)
    scope["study"](trial, "carry", 1, 10)
    assert calls == list(range(1, 13))


def test_reject_changed_or_duplicate_loop():
    for blob in (b"", LOOP + LOOP):
        with pytest.raises(ValueError):
            interruptible_carry(blob)


def test_substeps_preserve_one_action_per_tick(monkeypatch):
    from sim3d.isaac import integrate_ticks, physics_substeps

    source = b"""def run(self):
        self.apply()
        self.world.step(render=False)
"""
    for scene, count in (("hand-route", 2), ("detour", 1)):
        monkeypatch.setenv("SIM_SCENE", scene)
        assert physics_substeps() == count
        calls = []
        trial = SimpleNamespace(apply=lambda: calls.append("action"),
                                world=SimpleNamespace(step=lambda render: calls.append(render)))
        scope = {}
        exec(integrate_ticks(source, count), scope)  # noqa: S102 - fixed fixture
        scope["run"](trial)
        assert calls == ["action"] + [False] * count
    with pytest.raises(ValueError):
        integrate_ticks(source + source, 2)


def test_recorded_disturbance_is_applied_after_the_ros_controller(monkeypatch):
    import numpy as np
    from sim3d import residuals
    from sim3d.hand_drive import Drive

    base = np.zeros(18)
    command = np.r_[np.zeros(14), .010, .012]
    rows = np.c_[[0., 1.], np.full((2, 7), .038)]
    monkeypatch.setattr(residuals, "read_residuals", lambda source: {"carry": rows})
    calls = []
    robot = SimpleNamespace(
        get_joint_positions=lambda: base.copy(),
        get_joint_velocities=lambda: base.copy(),
        apply_action=lambda action: calls.append(action.joint_positions.copy()),
    )
    trial = SimpleNamespace(robot=robot, li=list(range(7)), ri=list(range(7, 14)), grip=[14, 15],
                            lgrip=[16, 17], phase="carry", phase_start=0, tick=60)
    lab = SimpleNamespace(HZ=120, drive_targets=lambda q, *args: q.copy())
    drive = Drive.__new__(Drive)
    drive.exchange = lambda *a: command.copy()
    drive.braking = False
    drive.attach(trial)
    peaks, applied = residuals.install(lab, trial, {"carry": {"command_s": 1.}}, None, drive=drive)
    robot.apply_action(SimpleNamespace(joint_positions=base.copy()))
    np.testing.assert_allclose(calls[-1][:7], 0.)
    np.testing.assert_allclose(calls[-1][7:14], .038)
    np.testing.assert_allclose(calls[-1][14:], [.010, .010, .012, .012])
    assert applied == peaks == {"carry": .038}
    # Hold frames and a new trajectory for the same phase do not replay an earlier error.
    drive.braking = True
    trial.tick = 180
    robot.apply_action(SimpleNamespace(joint_positions=base.copy()))
    np.testing.assert_allclose(calls[-1][7:14], .038)
    drive.braking = False
    trial.phase_start = 180
    trial.tick = 181
    robot.apply_action(SimpleNamespace(joint_positions=base.copy()))
    np.testing.assert_allclose(calls[-1][7:14], .038)
    trial.phase = "seat"
    robot.apply_action(SimpleNamespace(joint_positions=base.copy()))
    np.testing.assert_allclose(calls[-1][:14], 0.)


def test_three_bags_allow_support_contact_but_not_toppling_or_human_contact():
    from sim3d.isaac import row_outcome

    checks = dict(stable=True, deck_load=True, bottom=True, side_tilt=True,
                  lean=True, facing=True, row_y=True)
    report = dict(passed=True, failure_reason=None, row_order_and_spread_passed=True,
                  unexpected_packet_contacts=[], visitor_contacts=[], arm_fixture_or_self_contacts=[],
                  bag_results=[dict(bag=i, checks=checks.copy()) for i in (1, 2, 3)],
                  phases=[dict(bag=i, phase="seat",
                               contacts={f"/World/Pouch{i}/Band2|/World/Pouch{i-1}/Band1": 3})
                          for i in (2, 3)])
    result = row_outcome(report)
    assert result["placement_completed"]
    assert result["bag_support_contacts"] == [(2, "seat", 1), (3, "seat", 2)]
    for key in ("visitor_contacts", "arm_fixture_or_self_contacts", "unexpected_packet_contacts"):
        assert not row_outcome(dict(report, **{key: ["hit"]}))["placement_completed"]
    report["bag_results"][0]["checks"]["stable"] = False
    assert not row_outcome(report)["placement_completed"]
