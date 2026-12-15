"""Synchronized C² quintics with joint-wise velocity, acceleration and jerk limits."""
import numpy as np
from scipy.interpolate import BPoly

from tracking import TRANSIT_RATE

ARM_SPEED, ARM_ACCEL, ARM_JERK = .035, .014, .025  # rad and seconds
FINGER_SPEED, FINGER_ACCEL, FINGER_JERK = .005, .010, .035  # metres and seconds
HORIZON, BRAKE = .32, .36
TRAVEL_RATE, CONTACT_RATE, SEAT_RATE = 5.25, 3.5, 2.0
RAMP_RATE_LIMIT = 4.5
TRAVEL_STAGES = {'taught_start', 'right_approach', 'lift', 'carry_to_shelf', 'withdraw_from_shelf',
                 'clear_shelf', 'return_wrist', 'clear_before_home', 'return_to_start', 'natural_rest'}


def taught_arm_rate(stage):
    if stage == 'seat_on_shelf':
        return SEAT_RATE
    return TRAVEL_RATE if stage in TRAVEL_STAGES else CONTACT_RATE


def guarded_arm_rate(stage, loaded=False):
    # Keep contact speeds and the existing acceleration and jerk envelopes.
    # Empty transits can cruise faster; carrying limits the available preload.
    if stage in ('taught_start','withdraw_from_shelf','clear_shelf','return_wrist',
                 'clear_before_home','return_to_start','natural_rest'):
        return 6.75 if not loaded else TRAVEL_RATE
    if stage in ('lower_open_fingers', 'seat_lower_seam', 'release_lower_seam'):
        return SEAT_RATE
    if stage == 'carry_to_shelf':
        return 5.8
    return taught_arm_rate(stage)


def segment_bounds(curve):
    # Each segment lies inside the convex hull of its Bernstein coefficients.
    # Subdivision tightens that bound without relying on a sampling interval.
    c = curve.c
    for _ in range(3):
        rows = [c]
        while len(rows[-1]) > 1:
            prev = rows[-1]
            rows.append((prev[:-1] + prev[1:]) * .5)
        left = np.stack([r[0] for r in rows])
        right = np.stack([r[-1] for r in reversed(rows)])
        c = np.stack((left, right), axis=2).reshape(c.shape[0], -1, c.shape[-1])
    return np.max(abs(c).reshape(c.shape[0], len(curve.x)-1, 8, c.shape[-1]), axis=(0, 2))


def derivative_bound(curve):
    return segment_bounds(curve).max(axis=0)


def straight_cruise(start, end, velocities, limits, duration):
    """Shorten a straight arm span by cruising between two smooth velocity ramps."""
    delta = end - start
    axis = int(np.argmax(abs(delta)))
    if abs(delta[axis]) < 1e-10 or abs(delta[-1]) > 1e-12:
        return None
    # With zero endpoint accelerations, the old quintic lies on this line only
    # if both endpoint velocities point along it. Curved spans retain their spline.
    rates = velocities[:, axis] / delta[axis]
    if min(rates) < -1e-10 or not np.allclose(velocities, rates[:, None] * delta, rtol=1e-10, atol=1e-11):
        return None
    moving = delta != 0.
    speed, accel, jerk = (np.min(bound[moving] / abs(delta[moving])) for bound in limits)
    changes = np.maximum(0., speed - rates)
    # Cubic smoothstep in velocity has peak acceleration 1.5*dv/T and
    # peak jerk 6*dv/T². The ramp travels at its mean endpoint speed.
    ramps = np.maximum(1.5 * changes / accel, np.sqrt(6. * changes / jerk))
    distances = .5 * (speed + rates) * ramps
    coast = (1. - distances.sum()) / speed
    if coast <= 1e-6 or ramps.sum() + coast >= duration - 1e-6:
        return None
    knots = [(0., start, velocities[0])]
    cruise_velocity = speed * delta
    if ramps[0] > 1e-6:
        knots.append((ramps[0], start + distances[0]*delta, cruise_velocity))
    if ramps[1] > 1e-6:
        knots.append((ramps[0] + coast, end - distances[1]*delta, cruise_velocity))
    knots.append((ramps.sum() + coast, end, velocities[1]))
    times = [t for t, _, _ in knots]
    return BPoly.from_derivatives(times, [[q, v, np.zeros_like(q)] for _, q, v in knots])


def retime_straight_spans(curve, limits):
    positions = curve(curve.x)
    velocities = curve.derivative()(curve.x)
    endpoint_accel = curve.derivative(2)(curve.x)
    boundaries, waypoints, coefficients = [0.], [0.], []
    for i, duration in enumerate(np.diff(curve.x)):
        cruise = (straight_cruise(positions[i], positions[i+1], velocities[i:i+2], limits, duration)
                  if np.max(abs(endpoint_accel[i:i+2])) < 1e-9 else None)
        if cruise is None:
            coefficients.append(curve.c[:, i:i+1])
            boundaries.append(boundaries[-1] + duration)
        else:
            coefficients.append(cruise.c)
            boundaries.extend(boundaries[-1] + cruise.x[1:])
        waypoints.append(boundaries[-1])
    return BPoly(np.concatenate(coefficients, axis=1), boundaries), np.asarray(waypoints)


class Profile:
    def __init__(self, start, targets, arm_speed=ARM_SPEED, finger_speed=FINGER_SPEED, rate=1., arm_rate=1.,
                 blend=False, stop_at_knots=False, arm_time_scale=1.):
        poses = np.asarray((tuple(start), *targets), dtype=float)
        if arm_time_scale != 1. and np.ptp(poses[:, -1]) > 1e-10:
            raise ValueError("Arm transit time scaling requires a fixed finger command")
        rate *= arm_time_scale
        delta = np.diff(poses, axis=0)
        ramp_rate = min(arm_rate, RAMP_RATE_LIMIT)
        limits = [np.r_[np.full(len(start)-1, arm * (arm_rate if order == 1 else ramp_rate**order)), finger]
                  for order, (arm, finger) in enumerate(((arm_speed, finger_speed), (ARM_ACCEL, FINGER_ACCEL),
                                                         (ARM_JERK, FINGER_JERK)), 1)]
        # Through-knots retain their velocity. Only lengthen intervals whose
        # actual quintic derivatives exceed a limit, including stops and reversals.
        durations = np.maximum(.30 if blend else .55, np.max(abs(delta) / limits[0], axis=1))
        for _ in range(6):
            slopes = delta / durations[:, None]
            v = np.zeros_like(poses)
            before, after = slopes[:-1], slopes[1:]
            v[1:-1] = np.where(before * after > 0., np.sign(before) * np.minimum(abs(before), abs(after)), 0.)
            accelerations = np.zeros_like(poses)
            if stop_at_knots:
                # Preserve every straight collision-checked span on an OMPL route.
                # Rounding a corner can cut into a nearby pouch or shelf.
                v.fill(0.)
            elif blend:
                # Preserve through-velocity and curvature on monotone arm spans.
                # Reversals, fingers and both endpoints keep a stationary ramp.
                monotone = before[:,:-1]*after[:,:-1] > 0
                denom = durations[:-1,None]+durations[1:,None]
                accelerations[1:-1,:-1] = np.where(monotone,
                    np.clip(2.*(after[:,:-1]-before[:,:-1])/denom,-limits[1][:-1],limits[1][:-1]),0.)
            times = np.r_[0., np.cumsum(durations)]
            curve = BPoly.from_derivatives(times, [[q, u, a] for q,u,a in zip(poses,v,accelerations)])
            stretch = np.maximum.reduce([np.ones_like(durations), *(
                np.max(segment_bounds(curve.derivative(i)) / bound, axis=1) ** (1/i)
                for i, bound in enumerate(limits, 1))])
            if stretch.max() < 1.00001:
                break
            durations *= stretch
        # A final uniform stretch also covers adjacent-interval coupling.
        curve, waypoints = retime_straight_spans(BPoly(curve.c, times * stretch.max()), limits)
        self.knots = waypoints / rate
        self.duration = float(self.knots[-1])
        self.stop_at_knots = stop_at_knots
        self.slow_knot = None
        self.curve = BPoly(curve.c, curve.x / rate)
        self.velocity = self.curve.derivative()
        self.acceleration = self.velocity.derivative()
        # Increase refresh frequency with cruise speed and preserve the original
        # physical angular travel reserved for the buffered braking segment.
        self.window_scale = max(1., arm_speed * arm_rate / (ARM_SPEED * CONTACT_RATE)) * arm_time_scale
        self.horizon = HORIZON / self.window_scale
        self.brake = BRAKE / self.window_scale

    def retimed(self, times):
        return times + np.maximum(0., times - self.slow_knot) * (1 / TRANSIT_RATE - 1)

    def slow_after(self, committed):
        """Stretch the unsent suffix after a waypoint with zero speed and acceleration."""
        if not self.stop_at_knots or self.slow_knot is not None:
            return False
        if np.ptp(self.curve.c[..., -1]) > 1e-9:
            return False
        cuts = self.knots[1:-1]
        cuts = cuts[cuts >= committed]
        if not len(cuts):
            return False
        self.slow_knot = float(cuts[0])
        self.curve = BPoly(self.curve.c, self.retimed(self.curve.x))
        self.velocity = self.curve.derivative()
        self.acceleration = self.velocity.derivative()
        self.knots = self.retimed(self.knots)
        self.duration = float(self.knots[-1])
        return True

    def sample(self, t):
        t = float(np.clip(t, 0., self.duration))
        return self.curve(t), self.velocity(t), self.acceleration(t)

    def window(self, elapsed, *, horizon=None):
        start = max(0., elapsed - .08)
        end = min(self.duration, elapsed + (self.horizon if horizon is None else horizon))
        near_finish = self.duration - end <= self.brake/2
        until = self.duration if near_finish else end
        times = [start, *(k for k in self.curve.x[1:-1] if start < k < until), until]
        points = [(t, *self.sample(t)) for t in times]
        if not near_finish:
            q = self.curve(end + self.brake/2)
            points.append((end + self.brake, q, np.zeros_like(q), np.zeros_like(q)))
        return points, until


def arm_window(points, origin_ns, side):
    """Build the same stamped quintic JTC message for either ROS transport."""
    from builtin_interfaces.msg import Duration, Time
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from route import ARM

    offset = {"left": 0, "right": 7}[side]
    part = slice(offset, offset + 7)
    msg = JointTrajectory(joint_names=list(ARM[side]))
    sec, ns = divmod(int(origin_ns), 10**9)
    msg.header.stamp = Time(sec=sec, nanosec=ns)
    for t, q, v, a in points:
        sec, ns = divmod(round(t * 1e9), 10**9)
        msg.points.append(JointTrajectoryPoint(
            positions=q[part].tolist(), velocities=v[part].tolist(),
            accelerations=a[part].tolist(),
            time_from_start=Duration(sec=sec, nanosec=ns)))
    return msg
