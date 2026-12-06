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
        self.mock_validation_pending = False
        self.mock_validation_holds = {"right_approach", "natural_rest"}
        self.pouch_adjustment = None
        self.registered_epoch = None
        self.selected = None
        self.descent_steps = None

    def checkpoint(self, player, actual, velocity, *, retry_print=False):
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
        validation_hold = self.node.mock and self.mock_validation_pending
        if validation_hold:
            simulated = True
            self.mock_validation_pending = False
            self.mock_validation_holds.remove(self.phase)
        if (
            not simulated
            and not retry_print
            and (self.vision is None or not self.vision.blocked(actual))
        ):
            return actual, velocity
        if simulated and not validation_hold:
            self.injected = True
        report(
            "active_obstruction_hold",
            phase=self.phase,
            reason="mock stale RGB during validation"
            if validation_hold
            else "mock intrusion"
            if simulated
            else "held pouch registration unavailable"
            if retry_print
            else self.vision.reason,
            camera_timing=None if simulated else self.vision.timing(),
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
                    if retry_print:
                        print(
                            "胸鏡無法確認手中袋面，維持夾持。請勿伸手靠近。恢復後只會重新取像，量測通過才會下降。",
                            flush=True,
                        )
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
        if self.pouch_adjustment is not None:
            details["pouch_adjustment"] = self.pouch_adjustment

        def poll():
            previous = self.player.scene_resumes
            if (
                self.node.mock
                and op == "validate"
                and self.phase in self.mock_validation_holds
            ):
                self.mock_validation_pending = True
            self.node.pump(0.003)
            self.player.monitor()
            # Keep the worker pipe synchronized even when the operator resumes
            # during a request. The result is consumed, then invalidated below.
            return self.player.scene_resumes != previous

        while True:
            epoch = self.player.scene_resumes
            # Spline sampling and JSON work can span an RGB callback. Service
            # queued messages at this stopped boundary before checking their age.
            if self.vision is not None:
                self.node.pump(0.012)
            q, _ = self.player.monitor()
            if epoch == self.player.scene_resumes:
                bounded = [
                    max(lo, min(x, hi)) for x, (lo, hi) in zip(q, self.node.limits)
                ]
                if np.max(abs(np.subtract(bounded, q))) > 0.0088:
                    raise ValueError("measured joints outside planning range")
                try:
                    out = self.planner.request(dict(op=op, q=bounded, **details), poll)
                except ValueError:
                    # A rejected plan from a superseded scene has no authority either.
                    if epoch == self.player.scene_resumes:
                        raise
                else:
                    if epoch == self.player.scene_resumes:
                        break
            report(
                "active_plan_discarded",
                op=op,
                phase=self.phase,
                old_epoch=epoch,
                new_epoch=self.player.scene_resumes,
            )
            if op == "validate":
                # Only Player can reconstruct the profile from the measured
                # brake pose. Never resubmit the pre-hold points for execution.
                return None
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
        epoch = self.player.scene_resumes
        self.request(
            "validate",
            phase=self.phase,
            loaded=self.loaded,
            raised=self.raised,
            points=curve_samples(path),
        )
        if self.player.scene_resumes != epoch:
            return False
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

        return True

    def resume(self, remaining, *, correcting=False):
        if not remaining:
            return remaining
        # Unloaded transits and the carry can be reconnected to their goal.
        # Contact, lift, withdrawal and servo steps must retain all unissued
        # knots. Player rebuilds and collision-checks those from player.command.
        left = self.phase in ("left_observe", "left_aim", "natural_rest")
        transit = left or self.phase in (
            "taught_start",
            "carry_to_shelf",
            "return_wrist",
        )
        if correcting or not transit:
            report(
                "active_resume",
                phase=self.phase,
                strategy="REBUILD",
                remaining=len(remaining),
            )
            return remaining
        side = "left" if left else "right"
        target = remaining[-1]
        goal = target[:7] if left else target[7:14]
        result = self.request(
            "connect",
            side=side,
            goal=list(goal),
            loaded=self.loaded,
            replan=self.phase == "carry_to_shelf",
        )
        report(
            "active_resume",
            phase=self.phase,
            strategy=result["strategy"],
            remaining=len(result["path"]) - 1,
        )
        return self.targets(side, result["path"][1:], target[-1])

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

    def wrist_score(self, index, check):
        if self.node.mock:
            # Rehearse a good initial view followed by a failed confirmation.
            score = (0.878 if check == "scan" else 0.0) if index == 0 else 0.82
        else:
            score = self.vision.quality(self.player)
        report(
            "wrist_view_score",
            index=index,
            check=check,
            score=score,
            mock=self.node.mock,
        )
        return score

    def aim(self, index, goal):
        if np.allclose(goal, self.anchor[:7]):
            return True
        try:
            proposal = self.request("connect", side="left", goal=goal.tolist())
        except ValueError as exc:
            report("view_rejected", index=index, reason=str(exc))
            return False
        # An exploratory wrist adjustment must be a short checked span.
        if proposal["strategy"] != "DIRECT":
            report("view_rejected", index=index, reason="indirect search motion")
            return False
        self.move("left_aim", "left", proposal["path"][1:])
        return True

    def confirm_view(self, index):
        if self.wrist_score(index, "confirm") < 0.36:
            report("view_rejected", index=index, reason="fresh confirmation failed")
            return False
        if self.vision is not None:
            self.vision.require_wrist = True
        self.selected = self.anchor[:7]
        return True

    def seek(self, observer):
        from active.vision import candidate_views

        self.selected = None
        ranked = []
        for index, goal in enumerate(candidate_views(observer)):
            if not self.aim(index, goal):
                continue
            score = self.wrist_score(index, "scan")
            if score >= 0.76:
                if self.confirm_view(index):
                    return True
                # Do not let the previous high score block the next angle.
                continue
            if score >= 0.36:
                ranked.append((score, index, goal))
        for _, index, goal in sorted(ranked, key=lambda item: -item[0]):
            if self.aim(index, goal) and self.confirm_view(index):
                return True
        return False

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
            self.observe_then_pick(np.asarray(view["path"][-1]))
            return True

    def observe_then_pick(self, observer):
        if not self.seek(observer):
            # The operator stocks the taught feed before READY. A missing
            # wrist print is not evidence that the assisted feed is empty.
            report("assisted_pickup_without_wrist_print", candidates_exhausted=True)
            if not np.allclose(self.anchor[:7], observer):
                self.connect("left_observe", "left", observer)
            if self.vision is not None:
                self.vision.watch_wrist = True
        self.pick_and_place(observer)

    def prepare_pickup(self, observer):
        """Reserve chest visibility with the empty right arm still at rest."""

        def forecast():
            return self.request("pickup"), self.transfer(preview=True)

        pickup, plan = forecast()
        if self.vision is None:
            return pickup, plan
        vision = self.vision

        # Keep a margin below the live 72% interlock. Check the measured
        # result and replace BOTH previews whenever the observer moves.
        def coverage(left):
            fraction = vision.carry_coverage(left, plan, self.player)
            report(
                "chest_visibility_forecast", masked=round(fraction, 4), left=list(left)
            )
            return fraction

        actual, _ = self.player.monitor()
        if coverage(actual[:7]) <= 0.68:
            return pickup, plan
        for index, offset in enumerate((0.16, 0.20, 0.12), start=7):
            goal = np.array(self.anchor[:7])
            goal[1] = observer[1] - offset
            if coverage(goal) > 0.68 or not self.aim(index, goal):
                continue
            self.selected = None
            vision.watch_wrist = True
            vision.require_wrist = False
            self.confirm_view(index)
            pickup, plan = forecast()
            actual, _ = self.player.monitor()
            if coverage(actual[:7]) <= 0.68:
                return pickup, plan
        raise ValueError("no checked left viewpoint preserves chest coverage for carry")

    def register_pouch(self):
        from active.pouch import corrected_grasp

        self.stage("inspect_pouch")
        p = self.player
        while True:
            epoch = p.scene_resumes
            if p.grip is None or p.grip.hold is None or p.grip.lost is not None:
                raise RuntimeError("no verified grip at inspection")
            if self.node.mock:
                adjustment = [0.004, -0.002, 0.018]
            else:
                adjustment = self.vision.held_pouch(p)
            q, velocity = p.monitor()
            if epoch != p.scene_resumes:
                continue
            if adjustment is None:
                report("held_print_unresolved", phase=self.phase)
                self.checkpoint(p, q, velocity, retry_print=True)
                continue
            if p.grip is None or p.grip.hold is None or p.grip.lost is not None:
                raise RuntimeError("lost grip during inspection")
            if self.vision is not None:
                project = self.vision.project
                project.bag = corrected_grasp(project.nominal, adjustment)
            self.pouch_adjustment = adjustment
            self.registered_epoch = epoch
            report(
                "held_pouch_registered",
                epoch=epoch,
                mock=self.node.mock,
                dy_mm=round(1000 * adjustment[0], 2),
                dz_mm=round(1000 * adjustment[1], 2),
                roll_deg=round(float(np.degrees(adjustment[2])), 3),
            )
            return

    def measured_placement(self):
        # A pause while inspecting or solving invalidates the observations.
        # The first carry ends above the shelf and never authorizes descent.
        while True:
            self.register_pouch()
            try:
                plan = self.transfer()
            except ValueError:
                if self.registered_epoch != self.player.scene_resumes:
                    continue
                raise
            if self.registered_epoch != self.player.scene_resumes:
                continue
            self.move("carry_to_shelf", "right", plan["carry"][1:])
            if self.registered_epoch == self.player.scene_resumes:
                return plan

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

    def pick_and_place(self, observer):
        p = self.player
        pickup, plan = self.prepare_pickup(observer)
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
            self.vision.watch_wrist = False
        self.move("natural_rest", "left", plan["return_paths"]["left"][1:])

    def carry_and_seat(self, plan):
        for attempt in range(3):
            down = plan["final_descent"]["waypoints"][1:]
            self.descent_steps = len(down)
            try:
                self.move("carry_to_shelf", "right", plan["carry"][1:])
                if self.loaded and self.registered_epoch != self.player.scene_resumes:
                    plan = self.measured_placement()
                    down = plan["final_descent"]["waypoints"][1:]
                    self.descent_steps = len(down)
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
        while not self.node.mock:
            token = "PLACE-" + secrets.token_hex(2).upper()
            p.lease.place = None
            epoch = p.scene_resumes
            print(
                f"僅在目視確認袋底已有支撐、落點空出且人手離開後輸入 {token} 張爪。否則輸入 RED。",
                flush=True,
            )
            deadline = time.monotonic() + 60
            while p.lease.place != token.encode() and epoch == p.scene_resumes:
                p.wait(0.035)
                if epoch == p.scene_resumes and time.monotonic() > deadline:
                    raise RuntimeError("release confirmation expired")
            actual, _ = p.monitor()
            if epoch == p.scene_resumes:
                break
            p.check_seat(actual)
            report("placement_confirmation_revoked", phase=self.phase)
        else:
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
