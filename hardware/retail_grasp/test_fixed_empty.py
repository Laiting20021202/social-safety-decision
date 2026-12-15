"""No sockets or controller launch. Exercise the empty-transfer guards on a virtual clock."""

import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from fixed_empty import CLOSED, OPEN, PICK, SHELF, EmptyTransfer, transit, verify_route
from fixed_motion import CheckedPublisher, FixedSpanLag, FixedWaypointLag
from fixed_stream import MAX_TRAVEL, UPDATE, StationaryLeft
from route import ENCODER_TICK, FINGER, JOINTS, LEFT_FINGER
from tracking import TrackingProgress

# December 15 withdrawal and the stationary JTC reference observed after its last window.
START = (
    0.21612392724759416,
    0.5372206855964754,
    -0.5663090028832284,
    1.1229765328784065,
    -0.029804352914174596,
    0.7566121924559388,
    0.1671388529774848,
)
PARK = (
    -0.00007322180383742881,
    0.03746885133661243,
    -0.004465833610713156,
    0.012655215744766572,
    0.007847082591663963,
    -0.007374687818613379,
    -0.013848427221357209,
)
STOP = (
    -0.06172984630221301,
    0.7346141335733063,
    -1.23402638244606,
    1.4332890313364024,
    -0.28640522043146416,
    0.1410160010708159,
    -0.9037009590333667,
)


def config():
    return NS(right_park=PARK, limits=[(-3.14, 3.14)] * 14 + [(0.0002, 0.044)], open_m=0.0225, release_m=0.028)


def test_reconstruct_noon_window_and_check_every_fast_stop():
    start = (*([0.0] * 7), *START, 0.02558931560722258)
    path = transit(config(), start, returning=True, mode="fast-return")
    assert path.duration == pytest.approx(76.5651465127)
    assert path.horizon == pytest.approx(0.05166666667)
    np.testing.assert_allclose(path.curve(33.5 + path.horizon + path.brake / 2)[7:14], STOP, atol=1e-12, rtol=0)
    index = round(33.5 / UPDATE)
    assert path.lookahead[index] == pytest.approx(0.072793027)
    assert path.horizon <= min(path.lookahead) <= max(path.lookahead) <= 0.153334
    end = np.minimum(path.grid + path.lookahead + path.brake / 2, path.duration)
    assert np.max(abs(path.curve(end) - path.curve(path.grid))) <= MAX_TRAVEL + 1e-10
    assert np.max(abs(path.curve(33.5 + 0.08 + path.brake / 2) - path.curve(33.5))) > MAX_TRAVEL
    with pytest.raises(ValueError, match="time grid"):
        path.window(33.501)
    calls = []
    path.validate(NS(validate=lambda points, phase: calls.append((points, phase))), returning=True)
    assert {phase for pts, phase in calls} == {"withdraw_from_shelf", "return_wrist"}
    assert all(np.allclose(pts[0], start) for pts, phase in calls if phase == "withdraw_from_shelf")


@pytest.mark.parametrize(
    "ticks,command,stopped",
    [(0, 0.0006, True), (1, 0.0006, False), (1, 0.003, True), (-1, 0.0006, True), (1, 0.015, True)],
)
def test_slow_shoulder_requires_measurable_progress(ticks, command, stopped):
    guard = TrackingProgress(following_shoulder=True)
    q = np.zeros(14)
    r = q.copy()
    r[8] = 0.067
    assert not guard.lagging(1.0, q, r)
    q[8] += ticks * ENCODER_TICK
    r[8] += command
    assert bool(guard.lagging(1.121, q, r)) == stopped


def fixture(monkeypatch, *, arm=PARK, width=0.0002):
    drive = EmptyTransfer.__new__(EmptyTransfer)
    clock = NS(t=0.0, rate=1.0)
    state = NS(q=(*([0.0] * 7), *arm, width), finger=[], arm=[], tau=0.0, frozen=False)

    def pump(dt):
        clock.t += dt * clock.rate

    def now():
        return NS(nanoseconds=round(clock.t * 1e9))

    monkeypatch.setattr(time, "monotonic", lambda: clock.t)
    drive.node = NS(
        pump=pump,
        get_clock=lambda: NS(now=now),
        empty_cycle=True,
        stage="startup",
        last=(0.0, NS(name=[LEFT_FINGER], position=[0.0002])),
    )
    drive.config = config()
    drive.interlock = NS(revision=0, check=lambda: None)
    drive.mode, drive.gripper_hold = "fast-return", None
    drive.left_guard = StationaryLeft(state.q, 0.0002)
    drive.left_finger = 0.0002

    def wire(*, enabled):
        assert enabled
        return {
            name: (0.0 if state.frozen else clock.t, x, 1, state.tau if name == FINGER else None)
            for name, x in zip((*JOINTS, LEFT_FINGER), (*state.q, 0.0002), strict=True)
        }

    drive.wire = NS(current=wire)

    def read():
        drive.player.feedback_stamp = now().nanoseconds
        return state.q, (0.0,) * 15

    def finger(msg):
        (value,) = msg.data
        state.finger.append((drive.node.stage, value))
        state.q = (*state.q[:-1], float(np.clip(value, 0.00196, 0.025637)))

    def update(msg):
        assert len(msg.joint_names) == 7 and all(name.startswith("openarm_right_") for name in msg.joint_names)
        state.arm.append(drive.node.stage)
        # A kinematic test double adopts the latest finite target immediately.
        state.q = (*state.q[:7], *msg.points[-1].positions, state.q[-1])

    drive.player = NS(
        command=state.q,
        monitor=read,
        scene_resumes=0,
        grip=None,
        arm={"right": CheckedPublisher(NS(publish=update), drive.interlock)},
        finger=CheckedPublisher(NS(publish=finger), drive.interlock),
    )
    drive.placed = False
    drive.hold_reference = lambda q, side: q
    drive.validate = Mock()
    return drive, state, clock


def test_complete_empty_order_with_no_waypoint_stops(monkeypatch):
    drive, state, _ = fixture(monkeypatch)
    drive.execute_empty()
    np.testing.assert_allclose(state.q[7:14], PARK, atol=1e-12)
    assert state.q[-1] == pytest.approx(0.025637)
    assert {phase for phase, value in state.finger} == {"open_for_pickup", "grasp", "release"}
    assert [stage for i, stage in enumerate(state.arm) if i == 0 or state.arm[i - 1] != stage] == [
        "right_approach",
        "lift_carry_press",
        "withdraw_return",
    ]
    assert all(0.0002 <= value <= 0.028 for _, value in state.finger)


@pytest.mark.parametrize("fault", ["force", "frozen", "interlock", "moved"])
def test_opening_fails_closed_on_changed_evidence(monkeypatch, fault):
    drive, state, _ = fixture(monkeypatch, arm=SHELF, width=CLOSED)
    if fault == "force":
        state.tau = 0.4
    if fault == "frozen":
        state.frozen = True
    if fault == "interlock":
        drive.interlock.revision = 1
    if fault == "moved":
        state.q = (*state.q[:7], *PICK, CLOSED)
    with pytest.raises(RuntimeError):
        drive.finger_action(release=True)
    assert not state.arm


def test_steady_outside_goal_routes_to_correction_only_after_measured_dwell(monkeypatch):
    drive, state, clock = fixture(monkeypatch)
    want = list(state.q)
    want[7] += 0.035
    with pytest.raises(FixedWaypointLag):
        drive.endpoint(want)
    assert 0.50 <= clock.t < 0.60
    assert not state.arm
    clock.rate = 5.0
    with pytest.raises(FixedWaypointLag):
        drive.endpoint(want)
    assert clock.t > 3.5


def test_late_interlock_cannot_issue_an_expired_window(monkeypatch):
    drive, state, clock = fixture(monkeypatch, arm=START, width=OPEN)
    goal = (*state.q[:7], *PARK, OPEN)
    leg = transit(drive.config, state.q, returning=True, mode=drive.mode)
    drive.stream_hold = state.q, state.q, OPEN

    def check():
        if state.arm:
            clock.t += 0.2

    drive.interlock.check = check
    with pytest.raises(FixedSpanLag, match="refresh missed"):
        drive.follow_profile("right", leg, goal, period=UPDATE, grid=True)
    assert len(state.arm) == 1


def test_foreign_archive_is_rejected(tmp_path):
    archive = tmp_path / "not-take13"
    archive.write_bytes(b"")
    with pytest.raises(RuntimeError, match="selected take13"):
        verify_route(config(), archive, "steady")
