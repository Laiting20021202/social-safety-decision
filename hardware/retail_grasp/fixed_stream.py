"""Continuously interpolate one checked, empty right-arm transit between gripper actions."""
import math
import time

import numpy as np

from active.client import curve_samples
from active.hand_stop import LiftHold
from fixed_motion import FixedSpanLag
from native import report
from trajectory_profile import arm_window
from trajectory_profile import ARM_ACCEL, ARM_JERK, ARM_SPEED, BRAKE, HORIZON, Profile, derivative_bound

UPDATE = .020
TURN = .055
SPEED = 1.5 * ARM_SPEED
RETURN_SPEED = 3 * ARM_SPEED
MAX_TRAVEL = ARM_SPEED * (HORIZON + BRAKE / 2)


def through_points(poses):
    """Confine the interpolated turns to short spans either side of each joint waypoint."""
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        delta = b - a
        extent = max(abs(delta))
        if extent < 1e-8:
            raise ValueError("Repeated continuous waypoint")
        step = min(.35, TURN / extent) * delta
        if i:
            yield a + step
        if i + 2 < len(poses):
            yield b - step
        yield b


class RightTransit(Profile):
    """A fixed finger opening and a single time origin until the next measured stop."""

    def __init__(self, start, targets, limits, *, returning=False):
        poses = np.asarray([start, *targets], dtype=float)
        if (len(poses) < 3 or poses.shape[1:] != (15,) or not np.isfinite(poses).all()
                or np.any(poses[:, :7] != poses[0, :7]) or np.any(poses[:, -1] != poses[0, -1])):
            raise ValueError("Expected a right-only transit at constant opening")
        speed = RETURN_SPEED if returning else SPEED
        super().__init__(poses[0], list(through_points(poses)), arm_speed=speed, blend=True)
        if returning:
            self.brake = .230
        # Keep the previous maximum buffered angular travel, including the brake.
        self.horizon = min(HORIZON, MAX_TRAVEL / speed - self.brake / 2)
        self.bounds = np.asarray(limits, dtype=float)
        if self.bounds.shape != (15, 2) or not np.isfinite(self.bounds).all():
            raise ValueError("Invalid continuous joint limits")
        self.check_bounds(self.curve.c)
        for order, bound in enumerate((speed, ARM_ACCEL, ARM_JERK), 1):
            if max(derivative_bound(self.curve.derivative(order))) > bound + 1e-8:
                raise ValueError("Continuous reference exceeds a derivative limit")
        # At lower speeds reserve time up to v*t + a*t²/2 = MAX_TRAVEL.
        # The other certified bound is speed*t. Both include the stop target.
        self.grid = np.arange(math.ceil(self.duration / UPDATE)) * UPDATE
        v = np.max(abs(self.velocity(self.grid)), axis=1)
        travel_time = 2 * MAX_TRAVEL / (v + np.sqrt(v*v + 2*ARM_ACCEL*MAX_TRAVEL))
        # Never leave more unrefreshed motion time than the completed 1.5x run.
        self.lookahead = np.clip(travel_time - self.brake/2, self.horizon, MAX_TRAVEL / SPEED - BRAKE/2)
        if np.any(np.diff(self.grid + self.lookahead) <= 0):
            raise ValueError("Non-advancing continuous windows")

    def window(self, elapsed):
        index = round(elapsed / UPDATE)
        if not 0 <= index < len(self.grid) or abs(self.grid[index] - elapsed) > 1e-9:
            raise ValueError("Continuous window outside the checked time grid")
        return super().window(self.grid[index], horizon=self.lookahead[index])

    def check_bounds(self, positions):
        lo, hi = self.bounds.T
        if (not np.isfinite(positions).all() or np.any(positions < lo) or np.any(positions > hi)):
            raise ValueError("Continuous path or braking tail exceeds a joint limit")

    def sample_batches(self):
        """Check the main spline and every publishable JTC quintic stop with MoveIt."""
        times = []
        points = np.asarray(curve_samples(self, times=times))
        yield np.asarray(times), points
        # Each possible update is on the same grid as the publisher. Reconstruct
        # the last quintic from its exact (position, velocity, acceleration) data.
        ends = self.grid + self.lookahead
        braking = self.duration - ends > self.brake / 2
        end = ends[braking]
        if not len(end):
            return
        q = self.curve(end)
        dv = self.velocity(end) * self.brake / 5
        da = self.acceleration(end) * self.brake ** 2 / 20
        stop = self.curve(end + self.brake / 2)
        controls = np.stack((q, q + dv, q + 2*dv + da, stop, stop, stop))
        self.check_bounds(controls)
        if np.max(abs(controls - self.curve(self.grid[braking]))) > MAX_TRAVEL + 1e-10:
            raise ValueError("Braking hull exceeds the buffered travel limit")
        # The derivative's Bernstein hull bounds travel between adjacent samples.
        travel = np.max(np.sum(abs(5 * np.diff(controls, axis=0)), axis=-1), axis=0)
        steps = np.maximum(1, np.ceil(travel / .012).astype(int))
        for n in np.unique(steps):
            idx = steps == n
            for t in np.arange(1, n+1) / n:
                weights = [math.comb(5, j) * (1-t)**(5-j) * t**j for j in range(6)]
                pts = np.einsum('i,ijk->jk', weights, controls[:, idx])
                yield end[idx], pts

    def validate(self, drive, *, returning):
        """Check every possible finite stop, using the same shelf origin for every batch."""
        phases = ("withdraw_from_shelf", "return_wrist") if returning else ("lift", "carry_to_shelf", "press")
        cuts = self.knots[[2]] if returning else self.knots[[2, 5]]
        origin = self.curve(0.)
        count = 0
        for times, samples in self.sample_batches():
            groups = np.searchsorted(cuts, times, side="left")
            for i, phase in enumerate(phases):
                points = samples[groups == i]
                for start in range(0, len(points), 2000):
                    batch = points[start:start + 2000]
                    if phase == "withdraw_from_shelf":
                        batch = np.vstack((origin, batch))
                    drive.validate(batch, phase)
                    count += len(batch)
        return count


class PreparedStream:
    """Only issue the current, prechecked grid point before the prior brake starts."""

    def __init__(self, drive, path):
        self.drive = drive
        self.duration = path.duration
        self.prepared = []
        epoch = drive.player.scene_resumes
        for i, t in enumerate(path.grid):
            if i % 96 == 0:
                drive.poll()
                if epoch != drive.player.scene_resumes:
                    raise LiftHold("Hold changed during trajectory preparation")
            points, until = path.window(t)
            self.prepared.append((arm_window(points, 0, "right"), until))
        if hasattr(drive, "verify_stream_start"):
            drive.verify_stream_start()
        self.peaks = dict(pump=0., poll=0., guard=0., publish=0., gap=0.)
        self.sent = self.skipped = 0
        self.last_send = self.covered = None
        self.last_tick = -1
        self.tick_ns = round(UPDATE * 1e9)
        self.previous_ns = 0

    def begin_poll(self):
        self.start = time.monotonic()

    def end_pump(self):
        self.pumped = time.monotonic()
        self.peaks["pump"] = max(self.peaks["pump"], 1000*(self.pumped-self.start))

    def end_poll(self):
        self.peaks["poll"] = max(self.peaks["poll"], 1000*(time.monotonic()-self.pumped))

    def check_time(self, elapsed_ns):
        if elapsed_ns < self.previous_ns:
            raise FixedSpanLag("Trajectory clock moved backwards")
        self.previous_ns = elapsed_ns
        if self.covered is not None and self.covered < self.duration and elapsed_ns * 1e-9 >= self.covered:
            report("fixed_refresh_missed", phase=self.drive.node.stage, elapsed_s=elapsed_ns * 1e-9,
                   covered_s=float(self.covered), last_grid=self.last_tick, peaks_ms=self.peaks,
                   feedback_stamp_ns=self.drive.player.feedback_stamp)
            raise FixedSpanLag("Trajectory refresh missed. Holding last finite trajectory")

    def update(self, origin, elapsed_ns, publisher):
        self.check_time(elapsed_ns)
        tick = elapsed_ns // self.tick_ns
        if self.covered == self.duration or tick <= self.last_tick:
            return self.covered
        if tick >= len(self.prepared) or (self.last_tick < 0 and tick):
            raise FixedSpanLag("Missed the stationary start of the stream")
        msg, until = self.prepared[tick]
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(origin, 10**9)
        before = time.monotonic()

        def check_deadline():
            self.checked = time.monotonic()
            self.peaks["guard"] = max(self.peaks["guard"], 1000*(self.checked-before))
            now = self.drive.node.get_clock().now().nanoseconds - origin
            self.check_time(now)
            if now * 1e-9 >= until:
                raise FixedSpanLag("Next trajectory window expired before publication")

        publisher.publish(msg, before_send=check_deadline)
        now = time.monotonic()
        self.peaks["publish"] = max(self.peaks["publish"], 1000*(now-self.checked))
        if self.last_send is not None:
            self.peaks["gap"] = max(self.peaks["gap"], 1000*(now-self.last_send))
        self.skipped += tick - self.last_tick - 1
        self.last_send, self.last_tick, self.covered = now, tick, until
        self.sent += 1
        return until

    def report(self):
        report("fixed_stream_timing", phase=self.drive.node.stage, sent=self.sent,
               skipped=self.skipped, peaks_ms=self.peaks)


class StationaryLeft:
    """Reject drift immediately. Confirm a lone small speed excursion on fresh encoders."""

    def __init__(self, pose, finger):
        self.arm, self.finger = tuple(pose[:7]), finger
        self.pending = None

    def check(self, stamp, pose, velocity, finger):
        from fixed_motion import FINGER_TOL, SPEED_TOL
        from route import ENCODER_TICK, REST_ENCODER_BAND

        delta = np.abs(np.asarray(pose[:7]) - self.arm)
        speed = np.abs(velocity[:7])
        if not (delta.shape == speed.shape == (7,) and np.all(delta <= REST_ENCODER_BAND)
                and np.all(speed <= .045) and abs(finger - self.finger) <= FINGER_TOL):
            raise RuntimeError("Stationary left arm or finger moved")
        if np.all(speed <= SPEED_TOL):
            self.pending = None
            return
        if max(delta) > 2 * ENCODER_TICK or self.pending is not None and stamp != self.pending:
            raise RuntimeError("Left arm speed excursion persisted or accompanied displacement")
        self.pending = stamp
