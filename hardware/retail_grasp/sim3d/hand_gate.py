"""Simulator player for hand-only guarded carry."""

import os
import time

from sim3d.hand_capture import second_hand
from sim3d.sensor import Gate


class HandGate(Gate):
    def __init__(self, lab, trial):
        super().__init__(lab, trial)
        self.scenario = os.environ.get("SIM_HAND_SCENARIO", "reach")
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
        view = t.read_cameras(settle_render=True)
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
            "times_s": self.times,
            "settled": float(abs(t.robot.get_joint_velocities()[t.ri]).max()) < 0.045,
        }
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
            for attempt in range(30):
                t.hold(0.10)
                q = t.robot.get_joint_positions()
                path = np.tile(np.r_[q[t.ri], q[t.grip[0]]], (2, 1))
                action = self.observe(path, loaded=loaded)
                if action == "proceed":
                    return self.events[-1]["pose"]
            raise RuntimeError("A hand still blocks the pouch inspection pose")
        finally:
            self.pouch_prior = None

    def update_actors(self, tick):
        self.hand.step(tick)
        if self.other is None or self.launch_tick is None or tick % 4:
            return
        np = self.lab.np
        t = (tick - self.launch_tick) / self.lab.HZ
        progress = np.clip((t - 0.38) / 0.85, 0, 1) * np.clip((3.9 - t) / 0.75, 0, 1)
        self.other.pose(
            np.array([0.267, 0.44 - 0.46 * progress, 0.37]), float(0.80 * progress)
        )

    def recheck_hand(self, profile, start):
        np, t = self.lab.np, self.trial
        left = max(0.01, profile.duration - start)
        self.times = np.linspace(0, left, max(3, round(left / 0.04) + 1))
        path = profile.curve(np.minimum(start + self.times, profile.duration))
        stop = None
        for _ in range(55):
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

    def hold_tick(self, stop):
        t = self.trial
        stable = 0
        for _ in range(round(0.1 * self.lab.HZ)):
            t.step()
            peak = float(abs(t.robot.get_joint_velocities()[t.ri]).max())
            stable = stable + 1 if peak <= 0.045 else 0
        if stable >= round(0.05 * self.lab.HZ):
            stop.setdefault("first_settled_tick", t.tick)
            stop.setdefault("settled_tick", t.tick)
            stop["low_velocity_rad_s"] = peak
        else:
            stop.pop("settled_tick", None)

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
            if now - last >= 0.16 and now < profile.duration:
                self.pending = self.recheck_hand(profile, now)
                last = now
                if self.pending is not None:
                    return self.trial.q[self.trial.ri].copy()
            return profile.curve(now)[:7]

        return target
