"""Simulator player for hand-only guarded carry."""

import os
import time

from sim3d.sensor import Gate


class HandGate(Gate):
    def __init__(self, lab, trial):
        super().__init__(lab, trial)
        if os.environ.get("SIM_HAND_ROS") == "1":
            from isaacsim.core.utils.extensions import enable_extension

            enable_extension("isaacsim.ros2.bridge")
            from sim3d.hand_ros import HandROS
            from sim3d.hand_drive import Drive

            self.ros = HandROS(plant=True)
            self.drive = Drive(self.ros, self.folder)
            self.drive.attach(trial)
        self.strict = os.environ.get("SIM_HAND_REQUIRE_LIVE_TIMING") != "0"
        self.audit_sensors = []
        if os.environ.get("SIM_HAND_AUDIT") == "1":
            import omni.replicator.core as rep

            (self.folder / "audit").mkdir()
            for camera in (trial.chest, trial.side):
                sensor = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
                sensor.attach([camera.get_render_product_path()])
                self.audit_sensors.append(sensor)
        self.scenario = os.environ.get("SIM_HAND_SCENARIO", "reach")
        from sim3d.hand_capture import second_hand

        self.other = second_hand(self.hand) if self.scenario == "reach" else None
        self.launch_tick = None
        self.pouch_prior = None
        self.stop_events = []
        self.retiming = []
        self.receipt_gap = False
        self.carry_width = None
        self.observer = None

    def observe(self, remaining, loaded=True):
        # A pouch inspection can end at the first carry tick. Take a new
        # sensor sample after advancing the plant, never rename the old time.
        if self.encoder is not None and self.trial.tick <= self.encoder[0]:
            self.trial.hold(1.0 / self.lab.HZ)
        return super().observe(remaining, loaded=loaded)

    def image_packet(self):
        t = self.trial
        for packet in t.packets:
            packet.update_skin()
        # The fast path consumes only RGB from the same render, never cached depth.
        read_started = time.monotonic_ns()
        view = t.read_cameras(settle_render=not self.strict)
        packet = {
            "rgb": view["chest_rgb"],
            "wrist_rgb": view["left_rgb"],
            "chest_K": view["chest_K"],
            "wrist_K": view["left_K"],
            "chest_pose": view["base_from_chest"],
            "wrist_pose": self.observer.avatar_pose,
            "camera_stamps_ns": self.lab.np.full(
                2, 1_000_000_000 + round(t.tick * 1e9 / self.lab.HZ)
            ),
            "exposure_monotonic_ns": read_started,
            "confirmed_hold": bool(self.stop_events and "first_settled_tick" in self.stop_events[-1]
                                   and "resume_tick" not in self.stop_events[-1]),
            "jaw_positions": t.robot.get_joint_positions()[t.grip],
            "observer_velocity": t.robot.get_joint_velocities()[t.li],
            "observer_target": t.q[t.li].copy(),
            "controller_windows": self.drive.windows if self.ros else 0,
            "controller_steps": self.drive.steps if self.ros else 0,
            "times_s": self.times,
            "settled": (not self.stop_events or "first_settled_tick" not in self.stop_events[-1]
                        or "settled_tick" in self.stop_events[-1]) and self.arms_stopped() and (
                not self.ros or not self.drive.braking or self.drive.ns >= self.drive.stop_ns
            ),
            "receipt_gap": self.receipt_gap,
        }
        if self.audit_sensors:
            from sim3d.hand_capture import labels

            np = self.lab.np
            masks = np.stack([labels(s.get_data(), np) for s in self.audit_sensors])
            np.savez(
                self.folder / "audit" / f"sample-{self.seq:03d}.npz",
                tick=t.tick,
                labels=masks,
            )
        if self.pouch_prior is not None:
            packet.update(self.pouch_prior)
        return packet

    def arms_stopped(self):
        t = self.trial
        velocity = t.robot.get_joint_velocities()
        return all(abs(velocity[joints]).max() <= 0.045 for joints in (t.li, t.ri))

    def measure_pouch(self, outline, center, rotation, *, loaded):
        np, t = self.lab.np, self.trial
        if not loaded:
            self.carry_width = None
        prior = np.eye(4)
        prior[:3, :3], prior[:3, 3] = rotation, center
        self.pouch_prior = {"pouch_prior": prior, "pouch_outline": outline}
        self.times = np.array([0.0, 0.10])
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                # Stationary inspection uses the native camera period. A
                # physics substep alone is not another 15 Hz exposure.
                t.hold(1.0 / 15 if self.strict else 0.10)
                q = t.robot.get_joint_positions()
                path = np.tile(np.r_[q[t.ri], q[t.grip].mean()], (2, 1))
                action = self.observe(path, loaded=loaded)
                if action == "proceed":
                    return self.events[-1]["pose"]
            reason = self.events[-1].get("clock_hold") or self.events[-1].get("reason")
            raise RuntimeError(reason or "Hand blocked pouch inspection")
        finally:
            self.pouch_prior = None

    def update_actors(self, tick):
        self.hand.natural_reach(tick, scenario=self.scenario)
        if self.other is None or self.launch_tick is None:
            return
        np = self.lab.np
        t = (tick - self.launch_tick) / self.lab.HZ
        progress = np.clip((t - 0.38) / 0.85, 0, 1) * np.clip((3.9 - t) / 0.75, 0, 1)
        progress = progress**3 * (10 - 15 * progress + 6 * progress**2)
        lift = 0.045 * 4 * progress * (1 - progress)
        self.other.pose(
            np.array(
                [
                    0.267 + lift / 2,
                    0.59 - 0.61 * progress,
                    0.355 + 0.015 * progress + lift,
                ]
            ),
            float(0.57 * progress),
        )

    def check_width(self):
        from grip import MIN_WIDTH, MAX_WIDTH, retained_width

        t = self.trial
        width = float(t.robot.get_joint_positions()[t.grip].mean())
        command = float(t.q[t.grip].mean())
        if self.carry_width is None:
            self.carry_width = width
        if not (MIN_WIDTH <= width <= MAX_WIDTH
                and retained_width(width, self.carry_width, command)):
            raise RuntimeError("Carry grip displacement lost")

    def recheck_hand(self, profile, start):
        np, t = self.lab.np, self.trial
        left = max(0.01, profile.duration - start)
        self.times = np.linspace(0, left, max(3, round(left / 0.04) + 1))
        path = profile.curve(np.minimum(start + self.times, profile.duration))
        stop = None
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if stop is not None:
                q = t.robot.get_joint_positions()
                path[0] = np.r_[q[t.ri], q[t.grip].mean()]
            if self.strict:
                self.check_width()
            action = self.observe(path, loaded=True)
            if action == "proceed":
                if stop is not None:
                    if "settled_tick" not in stop:
                        self.hold_tick(stop)
                        continue
                    stop["resume_tick"] = t.tick
                    # Reconnect from measured joints after a stop. The checked
                    # suffix is sent back through this gate on re-entry.
                    q = t.robot.get_joint_positions()[t.ri]
                    remaining = self.lab.compact(path[:, :7])
                    if len(remaining) >= 2:
                        return np.vstack((q, remaining[1:])).tolist()
                return None
            if action == "reroute" and stop is not None and "settled_tick" in stop:
                stop["resume_tick"] = t.tick
                return self.events[-1]["path"]
            if stop is None:
                if self.ros:
                    self.drive.brake()
                t.q[t.ri] = t.robot.get_joint_positions()[t.ri]
                stop = {
                    "hold_tick": t.tick,
                    "observation": self.seq,
                    "initial_rad_s": self.events[-1]["sim_peak_velocity_rad_s"],
                    "reason": self.events[-1].get("reason"),
                    "conflict_s": self.events[-1].get("conflict_s"),
                    "unknown_in_route": self.events[-1].get("unknown_in_route"),
                }
                self.stop_events.append(stop)
            self.hold_tick(stop)
        raise RuntimeError("Hand-only carry did not find a fresh route")

    def check_latched_stop(self, item):
        """Observe braking and the remaining visitor motion, never resume a latch."""
        self.drive.brake()
        before = self.drive.windows
        if not self.stop_events or "resume_tick" in self.stop_events[-1]:
            self.stop_events.append(dict(hold_tick=self.trial.tick, observation=self.seq))
        stop = self.stop_events[-1]
        stop.update(latched_tick=self.trial.tick, latch=item["native_stop"])
        def finished():
            return self.hand.start is None and (
                self.other is None or self.launch_tick is None
                or self.trial.tick - self.launch_tick >= 3.9 * self.lab.HZ
            )

        try:
            # Include the delayed second hand. A contact still fails the trial.
            deadline = self.trial.tick + 4 * self.lab.HZ
            while self.trial.tick < deadline:
                self.hold_tick(stop)
                if finished() and "settled_tick" in stop:
                    break
        finally:
            stop.update(final_tick=self.trial.tick, reach_finished=finished(),
                        windows_after_latch=self.drive.windows - before)
        if stop["windows_after_latch"]:
            raise RuntimeError("A trajectory was issued during a latched stop")

    def hold_tick(self, stop):
        t = self.trial
        stable = stop.get("stable_ticks", 0)
        for _ in range(round(0.075 * self.lab.HZ) if self.strict else round(0.1 * self.lab.HZ)):
            t.step()
            if self.strict and self.carry_width is not None:
                self.check_width()
            peak = float(abs(t.robot.get_joint_velocities()[t.ri]).max())
            stable = stable + 1 if self.arms_stopped() else 0
        stop["stable_ticks"] = stable
        if stable >= round(0.05 * self.lab.HZ) and (not self.ros or self.drive.ns >= self.drive.stop_ns):
            stop.setdefault("first_settled_tick", t.tick)
            stop.setdefault("settled_tick", t.tick)
            stop["low_velocity_rad_s"] = peak
        else:
            stop.pop("settled_tick", None)

    def fresh(self):
        now = time.monotonic_ns()
        return (now <= getattr(self, "permit_until_ns", 0)
                and not (self.folder / "semantic-veto").exists())

    def command(self, profile):
        from tracking import TRANSIT_RATE, TransitLag

        pace = TransitLag()
        dynamic = self.ros and os.environ.get("SIM_REBUILD_CLOCK", "immediate") == "immediate"
        if self.launch_tick is None and self.scenario != "clear":
            self.launch_tick = self.trial.tick + round(0.25 * self.lab.HZ)
        last = -1.0

        def target(u):
            nonlocal last
            if self.pending is not None:
                return self.trial.q[self.trial.ri].copy()
            if (
                self.launch_tick is not None
                and self.trial.tick >= self.launch_tick
                and not self.tested
            ):
                self.hand.start = self.trial.tick
                self.tested = True
            now = u * profile.duration
            if self.ros and self.drive.dispatch_gap:
                # Neither arm received this window. Force the same fresh-pair
                # clearance sequence as an expired return from the bridge.
                self.receipt_gap = True
                self.drive.dispatch_gap = False
            expired = self.strict and (self.receipt_gap or not self.fresh())
            if expired or (now - last >= (0.05 if self.strict else 0.16) and now < profile.duration):
                self.pending = self.recheck_hand(profile, now)
                last = now
                if self.pending is not None:
                    return self.trial.q[self.trial.ri].copy()
            if dynamic and profile.slow_knot is None and self.drive.issued is not None:
                issued_profile, covered = self.drive.issued
                if issued_profile is profile and now < covered:
                    q = self.trial.robot.get_joint_positions()[self.trial.ri]
                    dq = self.trial.robot.get_joint_velocities()[self.trial.ri]
                    want, speed, _ = profile.sample(now)
                    stamp = round(self.trial.tick * 1e9 / self.lab.HZ)
                    lag = pace.update(stamp, q, want[:7], dq, speed[:7])
                    if lag is not None and profile.slow_after(max(covered, now + profile.horizon) + profile.brake):
                        axis, error = lag
                        self.retiming.append(dict(tick=self.trial.tick, joint=axis + 1,
                                                  error_rad=error, rate_scale=TRANSIT_RATE,
                                                  start_s=profile.slow_knot))
                        # Rebuild the timed hand forecast on the next exposure.
                        last = -1.
            if self.ros:
                self.drive.follow(profile, now, self.fresh if self.strict else None)
            return profile.curve(now)[:7]

        return target



def checked_replacements(gate):
    """Retain three retries without progress across independently cleared stops."""
    import numpy as np

    best = None
    stalled = 0
    while gate.pending is not None:
        if not gate.strict:
            if stalled == 3:
                break
            stalled += 1
        else:
            stop = gate.stop_events[-1]
            if "resume_tick" not in stop or "settled_tick" not in stop or "latched_tick" in stop:
                raise RuntimeError("Route replacement without a cleared stop")
            path = np.asarray(gate.pending, dtype=float)
            if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.isfinite(path).all():
                raise ValueError("Invalid remaining carry path")
            remaining = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if best is None or remaining < best - .012:
                best, stalled = remaining, 0
            else:
                stalled += 1
            stop.update(remaining_rad=remaining, stalled_rebuilds=stalled)
            if stalled >= 3:
                break
        yield gate.pending
    if gate.strict and getattr(gate, "ros", None) and gate.drive.dispatch_gap:
        raise RuntimeError("Hand clearance expired on final carry command")
