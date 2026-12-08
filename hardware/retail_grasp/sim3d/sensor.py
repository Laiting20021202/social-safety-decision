"""Isaac-side sensor/command boundary. No geometry of the test prop in requests."""

import json
import os
import time


class Gate:
    def __init__(self, lab, trial):
        self.lab, self.trial = lab, trial
        self.folder = lab.args.out
        self.mode = os.environ["SIM_SCENE"]
        self.ros = None
        self.seq = 0
        self.events = []
        self.fixed = False
        self.pending = None
        self.encoder = None
        self.moving_rad_s = float("inf")
        self.hand = None
        self.hand_misses = 0
        self.hand_samples = 0
        self.tested = self.mode in ("detour", "vase")
        if self.mode in ("hand", "handoff", "hand-route"):
            from visitor import Visitor, VisitorTask

            kind = VisitorTask if self.mode == "handoff" else Visitor
            self.hand = kind(trial, lab.HZ, self.folder)
        if self.mode == "vase":
            self.vase()
        self.prop = lab.FixedCuboid(
            prim_path="/World/VisitorCube",
            name="visitor_cube",
            position=lab.np.array(
                [0.172, -0.062, 0.347] if self.mode == "detour" else [1.5, 1.5, 0.2]
            ),
            size=1.0,
            scale=lab.np.array(
                [0.05, 0.065, 0.07] if self.mode == "detour" else [0.09, 0.09, 0.11]
            ),
            color=lab.np.array([0.95, 0.035, 0.01]),
        )
        self.prop.initialize()
        self.rgb()
        previous = self.rgb()
        view = trial.observe_cameras(settle_render=True)
        q = trial.robot.get_joint_positions()
        lab.np.savez(
            self.folder / "anchor.tmp.npz",
            previous=previous,
            rgb=view["chest_rgb"],
            q=lab.np.r_[q[trial.li], q[trial.ri], q[trial.grip].mean(), q[trial.lgrip].mean()],
            depth=view["chest_depth_m"],
            K=view["chest_K"],
            pose=view["base_from_chest"],
        )
        (self.folder / "anchor.tmp.npz").rename(self.folder / "anchor.npz")

    def vase(self):
        from isaacsim.core.api.objects import FixedCylinder

        np = self.lab.np
        # A narrow shelf lip holds the vase. Support it from the far side of
        # the cell so the fixture does not protrude into the low shelf stroke.
        self.lab.FixedCuboid(
            prim_path="/World/VisitorVase_support",
            name="vase_support",
            position=np.array([0.172, 0.055, 0.154]),
            size=1.0,
            scale=np.array([0.038, 0.045, 0.308]),
            color=np.array([0.19, 0.24, 0.28]),
        )
        self.lab.FixedCuboid(
            prim_path="/World/VisitorVase_stand",
            name="vase_shelf",
            position=np.array([0.172, -0.005, 0.3125]),
            size=1.0,
            scale=np.array([0.065, 0.176, 0.009]),
            color=np.array([0.19, 0.24, 0.28]),
        )
        for suffix, z, radius, height in (
            ("body", 0.348, 0.029, 0.062),
            ("neck", 0.385, 0.012, 0.023),
        ):
            prop = FixedCylinder(
                prim_path=f"/World/VisitorVase_{suffix}",
                name=f"vase_{suffix}",
                position=np.array([0.172, -0.062, z]),
                radius=radius,
                height=height,
                color=np.array([0.91, 0.43, 0.13]),
            )
            prop.initialize()

    def rgb(self):
        t = self.trial
        for obj in t.packets:
            obj.update_skin()
        for _ in range(7):
            t.world.render()
        return t.chest.get_rgba()[:, :, :3].copy()

    def image_packet(self):
        return {"rgb": self.rgb()}

    def observe(self, remaining, loaded=True):
        t, np = self.trial, self.lab.np
        self.seq += 1
        q = t.robot.get_joint_positions()
        current = np.r_[q[t.li], q[t.ri], q[t.grip].mean(), q[t.lgrip].mean()]
        if self.encoder is not None:
            last_tick, last_right = self.encoder
            dt = (t.tick - last_tick) / self.lab.HZ
            self.moving_rad_s = (
                float(np.max(abs(q[t.ri] - last_right)) / dt)
                if 0.10 <= dt <= 0.25
                else float("inf")
            )
        self.encoder = t.tick, q[t.ri].copy()
        name = f"sample-{self.seq:03d}"
        # The bridge reads this file before replying. Avoid synchronously
        # deflating and inflating both full RGB frames during a motion lease.
        write = np.savez
        packet = self.image_packet()
        if self.ros:
            self.ros.expose(packet, current)
        write(
            self.folder / (name + ".tmp.npz"),
            **packet,
            q=current,
            loaded=loaded,
            path=remaining,
            tick=t.tick,
            seq=self.seq,
        )
        (self.folder / (name + ".tmp.npz")).rename(self.folder / (name + ".npz"))
        if self.mode == "capture":
            return "capture"
        response = self.folder / (name + ".json")
        deadline = time.monotonic() + 90
        while not self.ros and not response.exists():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError("No fresh Temporal decision")
            time.sleep(0.01)
        item = self.ros.decision() if self.ros else json.loads(response.read_text())
        if self.mode == "hand-route" and os.environ.get("SIM_HAND_REQUIRE_LIVE_TIMING") != "0":
            age = time.monotonic_ns() - int(packet["exposure_monotonic_ns"])
            item["receipt_age_ms"] = age / 1e6
            self.permit_until_ns = int(packet["exposure_monotonic_ns"]) + 450_000_000
            if item.get("resumed"):
                self.permit_until_ns = min(
                    self.permit_until_ns, int(item["last_clear_semantic_ns"]) + 2_000_000_000
                )
            self.receipt_gap = age < 0 or not self.fresh()
            if self.receipt_gap:
                item.update(action="hold", resumed=False, live_action="hold",
                            reason="Stale response or pending semantic veto")
        if item["seq"] != self.seq or item["tick"] != t.tick:
            raise ValueError("Wrong simulation observation")
        item["sim_peak_velocity_rad_s"] = float(
            np.max(abs(t.robot.get_joint_velocities()[t.ri]))
        )
        item["sim_observed_rate_rad_s"] = (
            self.moving_rad_s if np.isfinite(self.moving_rad_s) else None
        )
        self.events.append(item)
        self.fixed |= bool(item.get("fixed_count"))
        print("TEMPORAL_ACTION", json.dumps(item), flush=True)
        if self.mode == "hand-route" and item.get("native_stop"):
            if self.ros and self.strict:
                self.check_latched_stop(item)
            raise RuntimeError("Native hand stop: " + item["native_stop"])
        return item["action"]

    def recheck(self, path, *, challenge=False, loaded=True):
        t, np = self.trial, self.lab.np
        if challenge and self.hand is not None:
            start = self.hand.start = t.tick
            steps, step = (32, 0.15) if self.mode == "handoff" else (23, 0.20)
            for _ in range(steps):
                t.hold(step)
                action = self.observe(path, loaded)
                # Score independently of the controller without supplying
                # any proxy pose, keypoints, or timing to its inputs.
                if self.mode == "handoff":
                    danger = 2.02 <= (t.tick - start) / self.lab.HZ <= 2.78
                elif self.hand.start is not None:
                    phase = ((t.tick - self.hand.start) / self.lab.HZ) % 1.50
                    danger = 0.48 <= phase <= 0.93
                else:
                    danger = False
                if danger:
                    self.hand_samples += 1
                    self.hand_misses += int(action == "proceed")
        elif challenge and self.mode != "clear":
            # The fixture moves into the *future* sweep. Ground truth is
            # available only to the test harness and collision scorer.
            self.prop.set_world_pose(position=np.array([0.292, -0.115, 0.314]))
            observed = False
            for _ in range(3):
                t.hold(0.15)
                action = self.observe(path)
                if self.mode == "withdraw":
                    if action != "hold":
                        raise RuntimeError("Missed a blocked carry")
                    observed |= "temporal_workspace" in self.events[-1].get(
                        "reason", ""
                    )
            if self.mode == "withdraw" and not observed:
                raise RuntimeError("Prop never reached the planning scene")
            self.prop.set_world_pose(position=np.array([1.5, 1.5, 0.2]))
        for i in range(9):
            if i or (challenge and self.mode != "clear"):
                t.hold(0.15)
            action = self.observe(path, loaded)
            if action in ("capture", "proceed"):
                return
            # Require two collision observations and a settled encoder window.
            # The planning service checks the origin from each exposure again.
            if (
                action == "reroute"
                and i
                and self.events[-2]["action"] == "reroute"
                and self.moving_rad_s < 0.025
                and self.events[-1]["sim_peak_velocity_rad_s"] < 0.045
            ):
                return self.events[-1]["path"]
        raise RuntimeError("No checked route from measured state")

    def command(self, profile):
        """Monitor simulated travel; introduce a box at an interior zero-speed knot."""
        np = self.lab.np
        internal = profile.knots[1:-1]
        if not len(internal) and not self.tested:
            raise RuntimeError("No interior stop in the carry")
        stop = (
            float(internal[np.argmin(abs(internal / profile.duration - 0.27))])
            if len(internal)
            else -1.0
        )
        last = 0.0
        self.pending = self.recheck(
            profile.curve(np.linspace(0, profile.duration, 401))
        )

        def target(u):
            nonlocal last
            if self.pending is not None:
                return self.trial.q[self.trial.ri].copy()
            now = u * profile.duration
            challenge = not self.tested and now >= stop
            if challenge or (now - last >= 0.36 and abs(now - stop) > 0.10):
                left = np.linspace(
                    max(0.0, now - 1 / self.lab.HZ),
                    profile.duration,
                    max(3, round(401 * (1 - u))),
                )
                last = now
                self.tested |= challenge
                self.pending = self.recheck(profile.curve(left), challenge=challenge)
                if self.pending is not None:
                    return self.trial.q[self.trial.ri].copy()
            return profile.curve(now)[:-1]

        return target
