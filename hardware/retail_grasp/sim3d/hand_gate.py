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
            "exposure_monotonic_ns": time.monotonic_ns(),
            "observer_velocity": t.robot.get_joint_velocities()[t.li],
            "observer_target": t.q[t.li].copy(),
            "controller_windows": self.drive.windows if self.ros else 0,
            "controller_steps": self.drive.steps if self.ros else 0,
            "times_s": self.times,
            "settled": float(abs(t.robot.get_joint_velocities()[t.ri]).max()) < 0.045,
        }
        if self.audit_sensors:
            from sim3d.hand_capture import labels

            np = self.lab.np
            masks = np.stack([labels(s.get_data(), np) for s in self.audit_sensors])
            np.savez_compressed(
                self.folder / "audit" / f"sample-{self.seq:03d}.npz",
                tick=t.tick,
                labels=masks,
            )
        if self.pouch_prior is not None:
            packet.update(self.pouch_prior)
        return packet

    def measure_pouch(self, outline, center, rotation, *, loaded):
        np, t = self.lab.np, self.trial
        prior = np.eye(4)
        prior[:3, :3], prior[:3, 3] = rotation, center
        self.pouch_prior = {"pouch_prior": prior, "pouch_outline": outline}
        self.times = np.array([0.0, 0.10])
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                t.hold(1.0 / self.lab.HZ if self.strict else 0.10)
                q = t.robot.get_joint_positions()
                path = np.tile(np.r_[q[t.ri], q[t.grip[0]]], (2, 1))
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
                path[0] = np.r_[q[t.ri], q[t.grip[0]]]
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
            peak = float(abs(t.robot.get_joint_velocities()[t.ri]).max())
            stable = stable + 1 if peak <= 0.045 else 0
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
            expired = self.strict and not self.fresh()
            if expired or (now - last >= (0.05 if self.strict else 0.16) and now < profile.duration):
                self.pending = self.recheck_hand(profile, now)
                last = now
                if self.pending is not None:
                    return self.trial.q[self.trial.ri].copy()
            if self.ros:
                self.drive.follow(profile, now, self.fresh if self.strict else None)
            return profile.curve(now)[:7]

        return target
