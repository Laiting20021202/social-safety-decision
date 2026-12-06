"""Supervised one-package control using measured starts and the native rolling JTC player."""

import json
import os
import secrets
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "single"))
from active.client import curve_samples, planning
from kinematics import tip_error
from native import report
from route import JOINTS, LEFT_FINGER, SHELF
from taught import load_route, stages_from_recording


class ReplanPlacement(Exception):
    """A stopped, compensated arm needs a new complete placement forecast."""


def require_start(req, rest, now_ns):
    q = np.array([req["joints"][n] for n in JOINTS])
    delta = abs(q - rest)
    if not np.isfinite(delta).all() or max(delta[:-1]) > 0.025 or delta[-1] > 0.002:
        raise RuntimeError("measured support pose changed after t0")
    if not 0 < now_ns - req["stamp_ns"] < 180e9:
        raise RuntimeError("expired t0 observation")


def begin(node, rest, payload):
    if payload != "package" or (
        not node.mock and os.getenv("OPENARM_VERIFY_LED") != "1"
    ):
        raise ValueError("active requires one package and attended lamp confirmation")
    taught = load_route()
    stages = stages_from_recording(taught, rest)
    node.validate_route(stages, taught)
    node.active_control = Active(node, rest, stages)
    from motion import execute

    report("trial_mode", route="active", payload=payload, contact_fixture=node.mock)
    execute(node, node.startup_pose, stages, payload, initial_command=rest)


class Active:
    def __init__(self, node, rest, stages):
        self.node = node
        self.rest = rest
        self.pickup = {s.name: s for s in stages if s.packet == 1}
        self.folder = (
            Path("/trial-log/active-data") if node.mock else HERE / "active-data"
        )
        self.vision = None
        self.capture = None
        self.raised = False
        self.loaded = False
        self.phase = "startup"
        self.injected = False
        self.selected = None
        self.descent_steps = None

    def checkpoint(self, player, actual, velocity):
        simulated = (
            self.node.mock
            and self.phase == "carry_to_shelf"
            and not self.injected
            and max(map(abs, velocity[:-1])) > 0.05
        )
        if self.node.mock and self.phase == "carry_to_shelf" and not self.injected:
            simulated = (
                simulated
                or np.linalg.norm(np.subtract(actual[7:14], self.anchor[7:14])) > 0.12
            )
        if not simulated and (self.vision is None or not self.vision.blocked(actual)):
            return actual, velocity
        if simulated:
            self.injected = True
        report(
            "active_obstruction_hold",
            phase=self.phase,
            reason="mock intrusion" if simulated else self.vision.reason,
        )
        clear_since = None
        token = None
        end = time.monotonic() + 60
        while time.monotonic() < end:
            self.node.pump(0.015)
            actual, velocity = player.feedback(observe=False)
            if player.grip is not None:
                player.grip.check(self.node.finger_sample)
            if (not simulated and self.vision.blocked(actual)) or max(
                map(abs, velocity[:-1])
            ) > 0.045:
                clear_since = token = None
                continue
            if clear_since is None:
                clear_since = time.monotonic()
            if time.monotonic() - clear_since < 0.70:
                continue
            if token is None:
                token = "RESUME-" + secrets.token_hex(2).upper()
                player.lease.resume = None
                if simulated:
                    player.lease.resume = token.encode()
                else:
                    print(
                        f"已停穩。確認障礙已移除、雙臂路徑淨空且夾持正常後輸入 {token}，中止請輸入 RED。",
                        flush=True,
                    )
            elif player.lease.resume == token.encode():
                player.lease.resume = None
                player.scene_resumes += 1
                player.command = (*actual[:-1], player.command[-1])
                player.brake_pose = actual[:-1]
                report("active_clear_stationary", phase=self.phase)
                return actual, velocity
        raise RuntimeError("obstruction hold expired")

    def request(self, op, **details):
        q, _ = self.player.monitor()
        epoch = self.player.scene_resumes

        def poll():
            self.node.pump(0.003)
            self.player.monitor()
            if self.player.scene_resumes != epoch:
                raise RuntimeError(
                    "scene changed during planning; stale result rejected"
                )

        # Only map the small supported boundary residual already accepted by Native.
        bounded = [max(lo, min(x, hi)) for x, (lo, hi) in zip(q, self.node.limits)]
        if np.max(abs(np.subtract(bounded, q))) > 0.0088:
            raise ValueError("measured joints outside planning range")
        out = self.planner.request(dict(op=op, q=bounded, **details), poll)
        if op == "transfer" and "placement_adjustment" in out:
            report(
                "active_placement_adjustment",
                initial=out["placement_adjustment"]["initial"],
                slot_m=out["slot_m"],
                tilt_rad=out["tilt_rad"],
                yaw_rad=out["yaw_rad"],
                solved_mm=out["final_descent"]["tip_error_mm"],
                solved_deg=out["final_descent"]["tip_error_deg"],
            )
        report(
            "active_plan",
            op=op,
            phase=self.phase,
            checks=out["state_checks"],
            strategy=out.get("strategy"),
            slot=out.get("slot_m"),
        )
        return out

    def validate(self, path):
        self.request(
            "validate",
            phase=self.phase,
            loaded=self.loaded,
            raised=self.raised,
            points=curve_samples(path),
        )
        if self.capture:
            trace = []
            link = "openarm_left_hand" if self.raised else SHELF["tip_link"]
            for q in path.curve(np.linspace(0, path.duration, 24)):
                frames = self.node.model.frames(
                    dict(zip((*JOINTS, LEFT_FINGER), [*q, 0.0]))
                )
                trace.append(
                    np.linalg.solve(frames["openarm_body_link0"], frames[link])[
                        :3, 3
                    ].tolist()
                )
            report(
                "active_path",
                phase=self.phase,
                capture_sha256=self.capture,
                trace=trace,
            )

    def resume(self, remaining):
        if remaining and self.phase == "carry_to_shelf":
            target = remaining[-1]
            result = self.request(
                "connect", side="right", goal=target[7:14], loaded=True, replan=True
            )
            return self.targets("right", result["path"][1:], target[-1])
        return remaining

    def correct_tracking(self, waypoint, remaining, tool):
        """Recover at the buffered stop, outside the streaming control loop."""
        player = self.player
        key = tool.precision
        registered = self.node.precision_frames[key]
        brake_target = self.node.tip(waypoint)
        epoch = player.scene_resumes
        try:
            # Use the existing measured-response servo and bounded joint trim.
            # Never overwrite the pickup or final release reference permanently.
            self.node.precision_frames[key] = brake_target
            actual = player.settled(waypoint, dwell=0.25, precision=key)
        finally:
            self.node.precision_frames[key] = registered
        distance, angle = tip_error(self.node.tip(actual), brake_target)
        report(
            "active_tracking_recovered",
            phase=self.phase,
            trigger_mm=1000 * tool.trigger[0] if tool.trigger else None,
            trigger_deg=float(np.degrees(tool.trigger[1])) if tool.trigger else None,
            brake_error_mm=1000 * distance,
            brake_error_deg=float(np.degrees(angle)),
        )
        if epoch != player.scene_resumes:
            return self.resume(remaining)
        if (
            self.descent_steps is not None
            and any(player.trim[:-1])
            and (
                self.phase == "carry_to_shelf"
                or (
                    self.phase == "seat_on_shelf"
                    and len(remaining) > self.descent_steps
                )
            )
        ):
            # Only replace the destination before entering the checked descent.
            # Let the caller atomically replace seat, withdrawal and both returns.
            self.anchor = waypoint
            raise ReplanPlacement
        if remaining and self.phase == "carry_to_shelf":
            # Reconnect from live feedback. Preserve every unvisited descent
            # knot in other phases. Player validates the rebuilt spline again.
            revised = self.request(
                "refine", path=[actual[7:14], *(q[7:14] for q in remaining)]
            )
            return self.targets("right", revised["path"][1:], remaining[-1][-1])
        return remaining

    def targets(self, side, waypoints, width):
        still = self.anchor
        return [
            (tuple(q) + still[7:14] if side == "left" else still[:7] + tuple(q))
            + (width,)
            for q in waypoints
        ]

    def stage(self, phase):
        self.phase = phase
        self.node.stage = "bag1/" + phase
        report("stage", name=phase, packet=1)

    def move(self, phase, side, path, width=None, precision=None, dwell=0.40):
        self.stage(phase)
        player = self.player
        self.raised = side == "left"
        width = self.anchor[-1] if width is None else width
        pts = self.targets(side, path, width)
        if not pts:
            raise ValueError("empty active segment")
        if precision == "seat":
            self.node.precision_frames["seat"] = self.node.tip(pts[-1])
        player.follow(pts)
        actual = player.settled(pts[-1], dwell=dwell, precision=precision)
        self.anchor = pts[-1]
        report("reached", name=phase, packet=1, positions=actual)
        return actual

    def connect(self, phase, side, goal, *, replan=False):
        result = self.request("connect", side=side, goal=list(goal), replan=replan)
        return self.move(phase, side, result["path"][1:])

    def seek(self, observer):
        from active.vision import candidate_views

        best = None
        for index, goal in enumerate(candidate_views(observer)):
            if index:
                try:
                    proposal = self.request("connect", side="left", goal=goal.tolist())
                except ValueError as exc:
                    report("view_rejected", reason=str(exc))
                    continue
                if proposal["strategy"] != "DIRECT":
                    continue
                self.move("left_aim", "left", proposal["path"][1:])
            score = (
                self.vision.quality(self.player)
                if self.vision
                else (0.0, 0.82)[min(1, index)]
            )
            report("wrist_view_score", index=index, score=score, mock=self.node.mock)
            if best is None or score > best[0]:
                best = score, goal
            if score >= 0.76:
                break
        if best is None or best[0] < 0.36:
            return False
        if not np.allclose(best[1], self.anchor[:7]):
            self.connect("left_aim", "left", best[1])
        if self.vision:
            if self.vision.quality(self.player) < 0.36:
                return False
            self.vision.require_wrist = True
        self.selected = self.anchor[:7]
        return True

    def run(self, player):
        from contextlib import ExitStack

        self.player = player
        player.packet = 1
        self.node.precision_frames = self.node.packet_frames[1]
        self.anchor = self.rest
        with ExitStack() as stack:
            if self.node.mock:
                from active.fixture import mock_input

                mock_input(self.folder, self.node.xml, self.rest)
            else:
                from active.vision import Cameras

                req = json.loads((self.folder / "request.json").read_text())
                require_start(req, self.rest, time.time_ns())
                self.capture = req["capture_sha256"]
                self.vision = stack.enter_context(Cameras(self.node, self.folder, req))
                self.vision.ready(player)
            self.planner = stack.enter_context(
                planning(self.folder, lambda: player.wait(0.02))
            )
            view = self.request("view")
            if "path" not in view or view["hand_lift_m"] < 0.08:
                raise ValueError("left observer unavailable")
            self.move("left_observe", "left", view["path"][1:])
            if not self.seek(np.array(view["path"][-1])):
                report("no_wrist_target_return", right_started=False)
                self.connect("natural_rest", "left", self.rest[:7])
                return False
            self.pick_and_place()
            return True

    def transfer(self, *, preview=False):
        # Re-solve from actual feedback once the pouch is lifted. An earlier
        # forecast has no authority to release or drive the controller.
        for attempt in range(2):
            try:
                return self.request(
                    "transfer",
                    rest=self.rest,
                    preview=preview,
                    trim=list(self.player.trim[:-1]),
                )
            except ValueError:
                if attempt:
                    raise

    def pick_and_place(self):
        p = self.player
        pickup = self.request("pickup")
        plan = self.transfer(preview=True)
        self.move("taught_start", "right", pickup["entry"][1:])
        approach = self.pickup["right_approach"].targets
        self.move(
            "right_approach",
            "right",
            [q[7:14] for q in approach],
            approach[-1][-1],
            precision="pickup",
            dwell=0.8,
        )
        self.stage("grasp")
        if self.node.mock:
            self.node.fixture_width = 0.009
        width = p.close_at_pickup("package")
        self.anchor = (*self.anchor[:-1], width)
        p.settled(self.anchor, dwell=1.2, precision="pickup")
        if p.grip is None or p.grip.hold is None:
            raise RuntimeError("no measured grip")
        if self.vision:
            self.vision.carrying = True
        self.move("lift", "right", [q[7:14] for q in self.pickup["lift"].targets])
        self.loaded = True
        if any(p.trim[:-1]):
            plan = self.transfer()
        else:
            plan["carry"] = self.request("refine", path=plan["carry"])["path"]
        plan = self.carry_and_seat(plan)
        self.release(plan)
        self.move("withdraw_from_shelf", "right", plan["withdraw"][1:])
        self.request("placed", box=plan["placed"])
        self.move("return_wrist", "right", plan["return_paths"]["right"][1:])
        if self.vision:
            self.vision.require_wrist = False
        self.move("natural_rest", "left", plan["return_paths"]["left"][1:])

    def carry_and_seat(self, plan):
        for attempt in range(3):
            down = plan["final_descent"]["waypoints"][1:]
            self.descent_steps = len(down)
            try:
                self.move("carry_to_shelf", "right", plan["carry"][1:])
                self.move(
                    "seat_on_shelf",
                    "right",
                    plan["approach"][1:] + down,
                    precision="seat",
                    dwell=1.2,
                )
                return plan
            except ReplanPlacement:
                if attempt == 2:
                    raise RuntimeError(
                        "tracking compensation did not stabilize"
                    ) from None
                report("active_tracking_replan", phase=self.phase, attempt=attempt + 1)
                plan = self.transfer()
            finally:
                self.descent_steps = None

    def release(self, plan):
        p = self.player
        self.stage("confirm_placement")
        # A nominal 4 mm gap to the envelope is not proof of seam support.
        # The operator must verify the actual placement before the first physical release.
        if not self.node.mock:
            token = "PLACE-" + secrets.token_hex(2).upper()
            p.lease.place = None
            epoch = p.scene_resumes
            print(
                f"僅在目視確認袋底已有支撐、落點空出且人手離開後輸入 {token} 張爪。否則輸入 RED。",
                flush=True,
            )
            deadline = time.monotonic() + 60
            while p.lease.place != token.encode():
                p.wait(0.035)
                if time.monotonic() > deadline or epoch != p.scene_resumes:
                    raise RuntimeError("invalidated release confirmation")
        actual, _ = p.monitor()
        p.check_seat(actual)
        if p.grip is None or p.grip.hold is None or p.grip.lost is not None:
            raise RuntimeError("no verified grip at release")
        if self.vision:
            self.vision.released = np.array(plan["placed"])
            self.vision.carrying = False
        self.loaded = False
        p.seat_anchor = self.anchor
        p.seated = True
        p.grip = None
        report(
            "release_at_shelf", packet=1, pose_error=self.node.tip_error(actual, "seat")
        )
        actual = self.move(
            "release_on_shelf",
            "right",
            [self.anchor[7:14]],
            0.028,
            precision="seat",
            dwell=1.0,
        )
        if abs(actual[-1] - 0.028) > 0.0017:
            raise RuntimeError("opening not verified")
        self.node.fixture_width = None
        p.seated = False
        report("gripper_open_verified", packet=1, measured_finger_m=actual[-1])
