"""Simulator player for hand-only guarded carry."""

import os

from sim3d.hand_capture import second_hand
from sim3d.sensor import Gate


class HandGate(Gate):
    def __init__(self, lab, trial):
        super().__init__(lab, trial)
        self.other = second_hand(self.hand)
        self.launch_tick = None
        self.pouch_prior = None

    def observe(self, remaining, loaded=True):
        # A pouch inspection can end at the first carry tick. Take a new
        # sensor sample after advancing the plant, never rename the old time.
        if self.encoder is not None and self.trial.tick <= self.encoder[0]:
            self.trial.hold(1.0 / self.lab.HZ)
        return super().observe(remaining, loaded=loaded)

    def image_packet(self):
        t = self.trial
        # Both observers are calibrated. The second camera uses its fixed
        # archived study pose in this first single-pouch controller trial.
        for packet in t.packets:
            packet.update_skin()
        view = t.read_cameras(settle_render=True)
        packet = {
            "rgb": view["chest_rgb"],
            "wrist_rgb": view["left_rgb"],
            "chest_K": view["chest_K"],
            "wrist_K": view["left_K"],
            "chest_pose": view["base_from_chest"],
            "wrist_pose": view["base_from_left"],
            "camera_stamps_ns": self.lab.np.full(
                2, 1_000_000_000 + round(t.tick * 1e9 / self.lab.HZ)
            ),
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
        if self.launch_tick is None or tick % 4:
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
        held = False
        for _ in range(55):
            if held:
                q = t.robot.get_joint_positions()
                path[0] = np.r_[q[t.ri], q[t.grip[0]]]
            action = self.observe(path, loaded=True)
            if action == "proceed":
                if held:
                    # Reconnect from measured joints after a stop. The checked
                    # suffix is sent back through this gate on re-entry.
                    q = t.robot.get_joint_positions()[t.ri]
                    remaining = self.lab.compact(path[:, :7])
                    if len(remaining) >= 2:
                        return np.vstack((q, remaining[1:])).tolist()
                return None
            if action == "reroute":
                return self.events[-1]["path"]
            if not held:
                t.q[t.ri] = t.robot.get_joint_positions()[t.ri]
                held = True
            t.hold(0.10)
        raise RuntimeError("Hand-only carry did not find a fresh route")

    def command(self, profile):
        if self.launch_tick is None and os.environ.get("SIM_HAND_SCENARIO") != "clear":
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
