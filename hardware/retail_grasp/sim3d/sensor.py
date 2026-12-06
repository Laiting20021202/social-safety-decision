"""Isaac-side sensor/command boundary. No geometry of the test prop in requests."""

import json
import os
import time


class Gate:
    def __init__(self, lab, trial):
        self.lab, self.trial = lab, trial
        self.folder = lab.args.out
        self.mode = os.environ["SIM_SCENE"]
        self.seq = 0
        self.events = []
        self.fixed = False
        self.pending = None
        self.hand = None
        self.hand_misses = 0
        self.hand_samples = 0
        self.tested = self.mode == "detour"
        if self.mode == "hand":
            from visitor import Visitor

            self.hand = Visitor(trial, lab.HZ, self.folder)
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
            q=lab.np.r_[q[trial.li], q[trial.ri], q[trial.grip[0]], q[trial.lgrip[0]]],
            depth=view["chest_depth_m"],
            K=view["chest_K"],
            pose=view["base_from_chest"],
        )
        (self.folder / "anchor.tmp.npz").rename(self.folder / "anchor.npz")

    def rgb(self):
        t = self.trial
        for obj in t.packets:
            obj.update_skin()
        for _ in range(7):
            t.world.render()
        return t.chest.get_rgba()[:, :, :3].copy()

    def observe(self, remaining, loaded=True):
        t, np = self.trial, self.lab.np
        self.seq += 1
        q = t.robot.get_joint_positions()
        current = np.r_[q[t.li], q[t.ri], q[t.grip[0]], q[t.lgrip[0]]]
        name = f"sample-{self.seq:03d}"
        np.savez(
            self.folder / (name + ".tmp.npz"),
            rgb=self.rgb(),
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
        while not response.exists():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError("No fresh Temporal decision")
            time.sleep(0.01)
        item = json.loads(response.read_text())
        if item["seq"] != self.seq or item["tick"] != t.tick:
            raise ValueError("Wrong simulation observation")
        self.events.append(item)
        self.fixed |= bool(item.get("fixed_count"))
        print("TEMPORAL_ACTION", json.dumps(item), flush=True)
        return item["action"]

    def recheck(self, path, *, challenge=False, loaded=True):
        t, np = self.trial, self.lab.np
        if challenge and self.hand is not None:
            self.hand.start = t.tick
            for _ in range(23):
                t.hold(0.20)
                action = self.observe(path, loaded)
                # Score independently of the controller without supplying
                # any proxy pose, keypoints, or timing to its inputs.
                if self.hand.start is not None:
                    phase = ((t.tick - self.hand.start) / self.lab.HZ) % 1.50
                    if 0.48 <= phase <= 0.93:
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
            # Require two collision observations and a stationary origin.
            if (
                action == "reroute"
                and i
                and self.events[-2]["action"] == "reroute"
                and np.max(abs(t.robot.get_joint_velocities()[t.ri])) < 0.045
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
