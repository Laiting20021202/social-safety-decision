"""Finite empty-arm stream checks without a live controller."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.interpolate import BPoly

from fixed_motion import CheckedPublisher, Drive, FixedSpanLag
from fixed_stream import RightTransit, SPEED, UPDATE
from trajectory_profile import ARM_SPEED, HORIZON, BRAKE


def transit():
    start = (0.,) * 14 + (.002,)
    targets = []
    for a, b in ((.08, -.02), (.16, .02), (.21, .09)):
        targets.append((*start[:7], a, b, *start[9:]))
    return RightTransit(start, targets, [(-1., 1.)]*14 + [(0., .044)])


def test_through_velocity_and_fixed_opening():
    p = transit()
    for t in p.knots[[2, 5]]:
        assert p.velocity(t)[7] > 0
        np.testing.assert_allclose(p.curve(t-1e-6), p.curve(t+1e-6), atol=2e-7)
    np.testing.assert_allclose(p.velocity([0., p.duration]), 0., atol=1e-10)
    assert SPEED * (p.horizon + p.brake/2) <= ARM_SPEED * (HORIZON + BRAKE/2) + 1e-12
    for _, pts in p.sample_batches():
        assert np.max(abs(pts[:, :7])) == 0.
        np.testing.assert_allclose(pts[:, -1], .002, atol=1e-12)


@pytest.mark.parametrize("issue", ["left", "finger", "repeat", "nan", "limit"])
def test_transit_refuses_wrong_side_opening_or_limits(issue):
    start = [0.] * 15
    targets = [start.copy(), start.copy()]
    targets[0][8], targets[1][8] = .1, .2
    if issue == 'repeat':
        targets[1] = targets[0].copy()
    else:
        i, v = {'left': (1, .1), 'finger': (14, .012), 'nan': (8, np.nan), 'limit': (9, -1.1)}[issue]
        targets[1][i] = v
    with pytest.raises(ValueError):
        RightTransit(start, targets, [(-1., 1.)]*15)


def test_braking_samples_match_jtc_quintic():
    p = transit()
    samples = list(p.sample_batches())[1:]
    for i in (5, 99, 235):
        points, until = p.window(i*UPDATE)
        a, b = points[-2:]
        assert a[0] == pytest.approx(until)
        poly = BPoly.from_derivatives([a[0],b[0]], [a[1:], b[1:]])
        brake = np.vstack([q[t == until] for t, q in samples])
        grid = np.linspace(a[0], b[0], len(brake)+1)[1:]
        np.testing.assert_allclose(brake, poly(grid), atol=1e-12)


@pytest.mark.parametrize("fault", [None, "overdue", "lead"])
def test_stream_publishes_checked_windows_and_settles_only_at_end(fault):
    p = transit()
    tick = [0.]
    sent = Mock()
    drive = Drive.__new__(Drive)
    def pump(dt):
        tick[0] += .3 if fault == "overdue" and tick[0] > .04 else dt
    clock = NS(now=lambda: NS(nanoseconds=round(tick[0]*1e9)))
    drive.node = NS(stage='test', pump=pump, get_clock=lambda: clock)
    drive.player = NS(scene_resumes=0, arm={'right':CheckedPublisher(NS(publish=sent), NS(check=lambda: None))},feedback_stamp=1000)
    def poll():
        q = p.sample(tick[0])[0]
        if fault == "lead":
            q[8] += .11
        return q, (0.,)*15
    drive.poll = poll
    drive.endpoint = Mock()
    goal = tuple(p.sample(p.duration)[0])
    if fault:
        with pytest.raises(FixedSpanLag):
            drive.follow_profile("right",p,goal,period=UPDATE,grid=True)
        drive.endpoint.assert_not_called()
        assert sent.call_count == (0 if fault == 'lead' else 3)
        return
    drive.follow_profile("right",p,goal,period=UPDATE,grid=True)
    drive.endpoint.assert_called_once_with(goal)
    assert sent.call_count > p.duration * 45
    for c in sent.call_args_list:
        msg, = c.args
        assert msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0
        assert all(v == 0. for v in msg.points[-1].velocities)


def test_tripled_return_cap_preserves_buffered_travel_and_limits():
    poses = [np.zeros(15) for _ in range(4)]
    poses[1][8], poses[2][8], poses[3][8] = .23, 1.8, .05
    p = RightTransit(poses[0],poses[1:],[(-2., 2.)]*15,returning=True)
    t = np.arange(0,p.duration,UPDATE)
    assert .09 < abs(p.velocity(t)).max() <= 3 * ARM_SPEED + 1e-8
    assert p.horizon > 2 * UPDATE
    delta = p.curve(np.minimum(t+p.horizon+p.brake/2,p.duration))-p.curve(t)
    assert np.max(abs(delta)) <= ARM_SPEED * (HORIZON+BRAKE/2) + 1e-10


def test_empty_right_shoulder_requires_repeated_progress():
    from tracking import TrackingProgress
    measured = [0.] * 14
    desired = measured.copy()
    fixed = TrackingProgress()
    moving = TrackingProgress(following_shoulder=True)
    for i in range(7):
        measured[8] = i*.003
        desired[8] = measured[8]+.071
        assert not moving.lagging(i*.13, measured, desired)
        stopped = fixed.lagging(i*.13, measured, desired)
    assert stopped
    assert moving.lagging(.92, measured, desired)
    desired[8] = measured[8]+.1051
    assert moving.lagging(.93, measured, desired)


def test_fixed_left_wrist_speed_and_position():
    from fixed_stream import StationaryLeft
    rest = (0.,)*15
    high = (*rest[:6], -.03663, *rest[7:])
    check = StationaryLeft(rest,.0002)
    check.check(10,rest,high,.0002)
    check.check(10,rest,high,.0002)
    check.check(11,rest,rest,.0002)
    check.check(12,rest,high,.0002)
    with pytest.raises(RuntimeError,match="persisted"):
        check.check(13,rest,high,.0002)
    for q, v, finger in [((.0026,*rest[1:]),rest,.0002), (rest,(.046,*rest[1:]),.0002),
                         (rest,rest,.002), ((.001,*rest[1:]),high,.0002),
                         (rest,(np.nan,*rest[1:]),.0002)]:
        with pytest.raises(RuntimeError):
            StationaryLeft(rest,.0002).check(10,q,v,finger)
