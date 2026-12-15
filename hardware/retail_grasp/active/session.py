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
from active.hand_pause import DIRECT_RIGHT, HAND_TRANSITS, hand_transit, motion_state
from active.lift import ObserverPathRejected
from active.obstacle import ObservationWindow, Region
from active.open_seam import PHASES as OPEN_SEAM_PHASES, observed_pouch_frame
from active.pouch import CARRY_TRIM_FRACTIONS, SHELF_RISES, pouch_hits_reference, pouch_hits_shelf
from active.recovery import align
from kinematics import tip_error
from native import report
from route import JOINTS, LEFT_FINGER, PINCH, RIGHT_ELBOW, SHELF, small_elbow_offset
from taught import load_route, stages_from_recording

SHOULDER_OFFSETS = (0.16, 0.20, 0.12, 0.24, 0.28)
TRANSITS = {
    "left_observe",
    "left_aim",
    "taught_start",
    "right_approach",
    "carry_to_shelf",
    "return_wrist",
    "natural_rest",
}
# Only previously modelled, continuously visible objects can persist into a
# contact sequence. Keep the exact contact targets and check each profile.
FOLLOW_THROUGH = TRANSITS | {
    "grasp",
    "lift",
    "inspect_pouch",
    "seat_on_shelf",
    "press",
    "confirm_placement",
    "release_on_shelf",
    "withdraw_from_shelf",
    "left_shelf_view", *OPEN_SEAM_PHASES,
}


def initial_coverage(folder, capture):
    """Use this capture's preview only to rank left-arm observations."""
    try:
        data = json.loads((folder / "plan.json").read_text())
        if not capture or data["capture_sha256"] != capture:
            return None
        plan = data["right_transfer"]
        paths = (plan["carry"], plan["approach"], plan["final_descent"]["waypoints"])
        for path in paths:
            q = np.asarray(path)
            if (
                q.ndim != 2
                or q.shape[1] != 7
                or not q.size
                or q.dtype.kind not in "iuf"
                or not np.isfinite(q).all()
                or np.any(np.abs(q.astype(float)) > 2 * np.pi)
            ):
                return None
        return {
            "carry": paths[0],
            "approach": paths[1],
            "final_descent": {"waypoints": paths[2]},
        }
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


class ReplanPlacement(Exception):
    """A stopped, compensated arm needs a new complete placement forecast."""


def require_start(req, rest, now_ns):
    measured = req.get("measured_joints", req["joints"])
    q = np.array([measured[n] for n in JOINTS])
    delta = abs(q - rest)
    if not np.isfinite(delta).all() or delta[-1] > 0.002:
        raise RuntimeError("measured support pose changed after t0")
    if not 0 < now_ns - req["stamp_ns"] < 180e9:
        raise RuntimeError("expired t0 observation")
    if max(delta[:-1]) <= 0.025:
        return bool(req.get("support_recovery"))
    # A changed left shoulder/elbow can invalidate the entire t0 forecast.
    # Only allow a new solve in the supported hanging region, never a
    # correction toward the old measurements.
    if (
        np.max(np.delete(delta[:-1], [0, 1, 3])) > 0.025
        or np.linalg.norm(delta[[0, 1, 3]]) > 0.08
        or any(
            abs(rest[side + j]) > bound
            for side in (0, 7)
            for j, bound in ((0, 0.20), (1, 0.20), (3, 0.28))
        )
    ):
        raise RuntimeError("measured support pose changed after t0")
    return True


def begin(node, rest, payload, *, keep_driver=False):
    observer = payload == "empty" and not node.mock and getattr(node, "hand_guard", None) is not None
    if (payload != "package" and not observer) or (
        not node.mock and os.getenv("OPENARM_VERIFY_LED") != "1" and not vars(node).get("direct_start")
    ):
        raise ValueError("active requires one package and attended lamp confirmation")
    taught = load_route()
    stages = stages_from_recording(taught, rest)
    node.validate_route(stages, taught)
    node.active_control = Active(node, rest, stages)
    node.active_control.observer_trial = observer
    from motion import execute

    report("trial_mode", route="active", payload=payload, contact_fixture=node.mock)
    execute(node, node.startup_pose, stages, payload, initial_command=rest, keep_driver=keep_driver)


class Active:
    def __init__(self, node, rest, stages):
        self.node = node
        self.rest = rest
        self.pickup = {s.name: s for s in stages if s.packet == 1}
        self.folder = (
            Path("/trial-log/active-data") if node.mock else getattr(node, "grasp_folder", HERE / "active-data")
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
        self.jaw_plane = False
        self.bottom_boxes = []
        self.registered_epoch = None
        self.selected = None
        self.descent_steps = None
        self.placement_rise = 0.
        self.at_observer_stop = False
        self.wrist_refreshes = 0
        self.recovery_axes = ()
        self.coverage_hint = None
        self.carry_slowdowns = 0
        self.carry_best = None
        self.carry_stalls = 0
        self.last_status = None
        self.obstacle = None
        self.transit = False
        self.sweep = None
        self.last_clear_log = None
        self.metric = None
        self.lift_guard = None
        self.observer_trial = False
        self.shelf_stop = False
        self.grasp_test = False
        self.auto_shelf = None
        self.hold_observer = False
        self.hand_goal = self.hand_remaining = None
        self.hand_detour = None

    def motion_status(self, actual, desired, velocity, speed_limit):
        if self.vision is None or self.grasp_test:
            return ""
        from active.vision import CHEST, WRIST

        vision = self.vision
        ages = vision.timing()["age_ms"]
        now = time.monotonic()
        checks = ""
        if self.last_status is not None:
            then, count = self.last_status
            if now > then:
                hz = (vision.checked_count - count) / (now - then)
                checks = f"  胸鏡檢查 {hz:.1f} Hz"
        self.last_status = now, vision.checked_count
        distance, _ = tip_error(self.node.tip(actual), self.node.tip(desired))
        peak = max(map(abs, velocity[:-1]))
        return (
            f"  右爪偏差 {1000 * distance:.1f} mm"
            f"  關節最快 {peak:.3f} rad/s（規劃上限 {speed_limit:.3f}）"
            f"  胸／腕畫面距今 {ages.get(CHEST, '—')}／{ages.get(WRIST, '—')} ms{checks}"
        )

    def refresh_delayed_wrist(self, player, actual, velocity):
        """Wait without publishing at a verified, empty, settled observation stop."""
        from active.vision import CHEST, MAX_AGE_NS, WRIST

        vision = self.vision
        if (
            not self.at_observer_stop
            or self.phase not in ("left_observe", "left_aim")
            or self.loaded
            or player.grip is not None
            or self.wrist_refreshes >= 4
            or vision.reason != f"stale RGB {WRIST}"
            or vision.errors
            or max(map(abs, velocity[:-1])) > 0.045
        ):
            return None
        after = time.time_ns()
        if after - vision.frames[WRIST][0] > MAX_AGE_NS + 100_000_000:
            return None
        deadline = time.monotonic() + 0.55
        seen = {CHEST: after, WRIST: after}
        count = dict.fromkeys(seen, 0)
        report("wrist_refresh_wait", phase=self.phase, timing=vision.timing())
        while time.monotonic() < deadline:
            self.node.pump(0.012)
            q, speed = player.feedback(observe=False)
            if (
                max(map(abs, speed[:-1])) > 0.045
                or np.max(abs(np.subtract(q[:-1], actual[:-1]))) > 0.005
            ):
                return None
            if vision.blocked(q):
                if (
                    vision.reason == f"stale RGB {WRIST}"
                    and not vision.errors
                    and time.time_ns() - vision.frames[WRIST][0]
                    <= MAX_AGE_NS + 100_000_000
                    and not count[WRIST]
                ):
                    continue
                return None
            for name, previous in seen.items():
                stamp = vision.frames[name][0]
                if stamp > previous:
                    seen[name] = stamp
                    count[name] += 1
            if min(count.values()) >= 3 and time.monotonic() < deadline:
                self.wrist_refreshes += 1
                report(
                    "wrist_refresh_clear",
                    phase=self.phase,
                    frames=count,
                    count=self.wrist_refreshes,
                )
                return q, speed
        return None

    def visible_obstacle(self):
        vision = self.vision
        if (
            not (vision.reason or "").startswith("RGB change ")
            or not vision.fresh_pair()
        ):
            return None
        return Region.observe(vision.change)

    def outside_route(self, actual):
        """Only an active, validated profile may exclude off-route motion."""
        camera = self.vision
        if (
            self.sweep is None
            or self.obstacle is not None
            or not self.transit
            or not (camera.reason or "").startswith("RGB change ")
            or not camera.change
            or not camera.fresh_pair()
        ):
            return False
        verdict = self.sweep.assess(camera.change, actual)
        info = camera.change[0]
        info["path_check"] = verdict
        if verdict != "outside_3d" or not camera.fresh_pair():
            return False
        now = time.monotonic()
        if self.last_clear_log is None or now - self.last_clear_log >= 2.0:
            report(
                "active_change_outside_route",
                phase=self.phase,
                area_px=info["area_px"],
                bbox_xywh=info["bbox_xywh"],
                checked_poses=self.sweep.samples,
            )
            self.last_clear_log = now
        return True

    def checkpoint(
        self, player, actual, velocity, *, retry_print=False, wait_for_clear=False
    ):
        guard = getattr(self.node, "hand_guard", None)
        if guard is not None and guard.paused is True:
            from active.hand_pause import wait_clear

            return wait_clear(self, player, guard, report, feedback=(actual, velocity))
        if self.lift_guard is not None:
            if retry_print or wait_for_clear:
                self.lift_guard.stop("Observer requires a new stationary observation")
            self.lift_guard.check_scene(self, player, actual)
            return actual, velocity
        if getattr(self, "metric", None) is not None:
            bag = self.vision.project.bag if self.vision is not None else None
            placed = self.vision.released if self.vision is not None else None
            self.metric.sync_context(self.loaded, bag, placed)
            scene = self.metric.current(player.lease)
            healthy = self.node.mock or self.vision.temporal_health()
            reason = (
                self.metric.assess(scene, self.sweep, actual)
                if healthy
                else "camera feedback stale"
            )
            if reason or retry_print or wait_for_clear:
                return self.metric.wait(
                    self,
                    player,
                    actual,
                    velocity,
                    reason or "waiting for a new stationary observation",
                    changed=wait_for_clear,
                    force_new=retry_print,
                )
            return actual, velocity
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
        if not simulated and not retry_print and not wait_for_clear:
            if self.vision is None:
                return actual, velocity
            blocked = self.vision.blocked(actual)
            if self.grasp_test and blocked:
                raise RuntimeError("Hand camera unavailable: " + str(self.vision.reason))
            # A new camera pair can request a hold during blocked() itself.
            if guard is not None and guard.paused is True:
                from active.hand_pause import wait_clear
                return wait_clear(self, player, guard, report, feedback=(actual, velocity))
            if self.obstacle is not None:
                # A corridor is valid only for the same still-visible object.
                # Disappearance, drift or occlusion invalidates it as well.
                if (
                    self.phase in FOLLOW_THROUGH
                    and blocked
                    and self.obstacle.matches(self.visible_obstacle())
                ):
                    return actual, velocity
            elif not blocked or self.outside_route(actual):
                return actual, velocity
            else:
                refreshed = self.refresh_delayed_wrist(player, actual, velocity)
                if refreshed is not None:
                    return refreshed
        self.sweep = None
        previous = self.obstacle
        rejected = previous if wait_for_clear else None
        self.obstacle = None
        if simulated and not validation_hold:
            self.injected = True
        detected = time.monotonic()
        change = None
        if not simulated and not retry_print:
            reason = self.vision.reason or "障礙物位置或可見範圍改變"
            if reason and reason.startswith("RGB change "):
                change = self.vision.record_change()
                info = change if isinstance(change, dict) else {}
                overlap = info.get("potential_overlap")
                if overlap:
                    reason = f"視線禁區可能與 {overlap['component']} 的 3D 範圍重疊"
                else:
                    reason = "目前視野或路線資料不足，無法排除碰撞"
            print(
                f"暫停送出軌跡。{reason}。停穩後自動重看與規劃，不用輸入恢復碼。請保持淨空。",
                flush=True,
            )
        report(
            "active_obstruction_hold",
            phase=self.phase,
            reason="mock stale RGB during validation"
            if validation_hold
            else "mock intrusion"
            if simulated
            else "held pouch registration unavailable"
            if retry_print
            else self.vision.reason or "observation did not stabilize",
            camera_timing=None if simulated else self.vision.timing(),
            rgb_change=change,
        )
        clear_since = None
        window = ObservationWindow()
        stopped = False
        next_status = detected
        next_region = detected
        blocked_samples = moving_samples = 0
        end = time.monotonic() + 60
        while time.monotonic() < end:
            self.node.pump(0.015)
            actual, velocity = player.feedback(observe=False)
            if player.grip is not None:
                player.grip.check(self.node.finger_sample)
            peak = float(max(map(abs, velocity[:-1])))
            moving = peak > 0.045
            if not moving and not stopped:
                # A sampled velocity threshold, not a measured stopping distance.
                report(
                    "active_hold_low_velocity",
                    phase=self.phase,
                    elapsed_ms=round(1000 * (time.monotonic() - detected), 1),
                    mock=bool(simulated),
                )
                stopped = True
            blocked = not simulated and self.vision.blocked(actual)
            hidden = previous is not None and not previous.observable(
                self.vision, clearing=not blocked
            )
            blocked = blocked or hidden
            now = time.monotonic()
            blocked_samples += int(blocked)
            moving_samples += int(moving)
            if blocked or moving:
                clear_since = None
            elif clear_since is None:
                clear_since = now
            # A fresh, unchanged pair is required even when callbacks are
            # faster than the camera. Wait through motion and invalid views.
            obstacle = None
            if blocked and not moving and not hidden and retry_print and previous:
                if previous.matches(self.visible_obstacle()):
                    obstacle = previous
            elif (
                blocked
                and not moving
                and not hidden
                and self.transit
                and not retry_print
            ):
                obstacle = self.visible_obstacle()
                if (
                    rejected
                    and obstacle
                    and max(abs(a - b) for a, b in zip(rejected.box, obstacle.box)) <= 2
                ):
                    obstacle = None
            if moving or (blocked and obstacle is None):
                window.reset()
                ready = False
            elif simulated:
                ready = clear_since is not None and now - clear_since >= 0.70
            else:
                ready = window.add(self.vision.fresh_pair(), obstacle)
                if obstacle is None:
                    ready = (
                        ready and clear_since is not None and now - clear_since >= 0.70
                    )
            if not simulated and self.capture and now >= next_region:
                camera = self.vision
                region = (
                    camera.change[0]
                    if camera.change
                    and camera.fresh_pair()
                    and (camera.reason or "").startswith("RGB change ")
                    else {}
                )
                report(
                    "active_region",
                    capture_sha256=self.capture,
                    bbox_xywh=region.get("bbox_xywh"),
                    stamp_ns=region.get("stamp_ns"),
                )
                next_region = now + 0.2
            if not simulated and now >= next_status:
                report(
                    "active_hold_status",
                    phase=self.phase,
                    elapsed_ms=round(1000 * (now - detected), 1),
                    reason="previous obstacle not visibly clear"
                    if hidden
                    else self.vision.reason
                    if blocked
                    else None,
                    peak_rad_s=round(peak, 5),
                    moving=moving,
                    blocked_samples=blocked_samples,
                    moving_samples=moving_samples,
                    clear_ms=round(1000 * (now - clear_since), 1)
                    if clear_since is not None
                    else 0,
                    awaiting_confirmation=False,
                    fresh_pairs=window.count,
                    fresh_camera_pair=bool(self.vision.fresh_pair()),
                    stationary_candidate=obstacle is not None,
                    rgb_check=self.vision.alignment
                    if isinstance(self.vision.alignment, dict)
                    else None,
                    waiting_for_clear=wait_for_clear,
                )
                next_status = now + 3.0
            if not ready:
                continue
            self.obstacle = window.region
            player.lease.resume = None
            player.scene_resumes += 1
            self.coverage_hint = None
            player.command = (*actual[:-1], player.command[-1])
            player.brake_pose = actual[:-1]
            if self.obstacle is not None:
                report(
                    "active_obstacle_replan",
                    phase=self.phase,
                    bbox_xywh=self.obstacle.box,
                    fresh_pairs=window.count,
                    epoch=player.scene_resumes,
                )
                print(
                    "障礙輪廓穩定，先把整段視線列為禁入範圍。路徑檢查通過才繼續。",
                    flush=True,
                )
            else:
                report(
                    "active_clear_stationary",
                    phase=self.phase,
                    fresh_pairs=window.count,
                    epoch=player.scene_resumes,
                )
                if not simulated:
                    print("畫面已恢復且雙臂停穩，從實測位置重新檢查。", flush=True)
            return actual, velocity
        raise RuntimeError("obstruction hold expired")

    def request(self, op, **details):
        if self.pouch_adjustment is not None:
            details["pouch_adjustment"] = self.pouch_adjustment
            if self.jaw_plane:
                details["jaw_plane"] = True
        return_plan = op == "finish_seam" or (op == "connect" and details.get("return_replan") is True)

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
            # A scene may change during a request. Consume the old reply
            # before retrying to keep the worker pipe synchronized.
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
                if op == "recheck_start" and self.recovery_axes:
                    for name in self.recovery_axes:
                        i = JOINTS.index(name)
                        if (
                            self.grasp_test
                            and self.recovery_axes == {RIGHT_ELBOW}
                            and small_elbow_offset(q[i], self.node.limits[i][0])
                        ):
                            continue
                        if not np.isfinite(q[i]) or bounded[i] != q[i]:
                            raise ValueError(
                                f"{name} 校正後實測 {q[i]:.6f} rad 仍超界，維持支撐，尚未抬臂。"
                            )
                if np.max(abs(np.subtract(bounded, q))) > 0.0088:
                    raise ValueError("measured joints outside planning range")
                try:
                    if op == "transfer":
                        motion_state(self.node, "planning")
                    started = time.monotonic()
                    command = dict(op=op, q=bounded, **details)
                    if self.grasp_test and op == "validate" and self.phase in OPEN_SEAM_PHASES:
                        row = self.node.current_pouch_track()
                        frame, source = observed_pouch_frame(row, np.eye(4), time.time_ns())
                        if source != "registered_release" and row["stamp_ns"] > getattr(self, "seam_observed_ns", 0):
                            command["placed_observation"] = frame.tolist()
                            self.seam_observed_ns = row["stamp_ns"]
                    if self.metric is not None:
                        # Keep the worker's current geometry stable for this
                        # transaction. Poll still services feedback and map expiry.
                        scene = self.metric.current(self.player.lease)
                        if scene is None:
                            continue
                        self.metric.accept(scene)
                        command["temporal_scene"] = scene
                    elif self.vision is not None:
                        command["rgb_obstacle"] = (
                            self.obstacle.box if self.obstacle else None
                        )
                    if return_plan:
                        report("return_plan_requested", op=op, phase=self.phase, scene_epoch=epoch,
                               **{key: command[key] for key in ("q", "frame", "rest", "side", "goal") if key in command})
                    out = self.planner.request(command, poll)
                except ValueError as exc:
                    # A rejected plan from a superseded scene has no authority either.
                    if epoch == self.player.scene_resumes:
                        if self.grasp_test and self.loaded and (pouch_hits_shelf(exc) or pouch_hits_reference(exc)):
                            raise
                        metric_blocked = (
                            self.metric is not None and "temporal_workspace" in str(exc)
                        )
                        if (self.obstacle is None and not metric_blocked) or op not in (
                            "connect",
                            "validate",
                            "approach",
                            "pickup",
                            "transfer",
                            "refine",
                        ):
                            raise
                        report(
                            "active_detour_blocked", phase=self.phase, reason=str(exc)
                        )
                        print(
                            "目前沒有通過檢查的繞行路線，保持停止，等畫面清空後自動重算。",
                            flush=True,
                        )
                        actual, speed = self.player.feedback(observe=False)
                        self.checkpoint(self.player, actual, speed, wait_for_clear=True)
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
        if return_plan:
            report("return_plan_accepted", op=op, phase=self.phase, scene_epoch=epoch,
                   paths=out["return_paths"] if op == "finish_seam" else out["path"])
        report(
            "active_plan",
            op=op,
            phase=self.phase,
            checks=out["state_checks"],
            elapsed_ms=round(1000 * (time.monotonic() - started), 1),
            strategy=out.get("strategy"),
            carry_reference=out.get("carry_reference"),
            carry_height=out.get("carry_height"),
            repaired_spans=out.get("repaired_spans"),
            slot=out.get("slot_m"),
        )
        return out

    def validate(self, path):
        # The replay holds its last checked stance while the next waypoint is being validated.
        if not self.grasp_test:
            self.sweep = None
        epoch = self.player.scene_resumes
        times = []
        guard = getattr(self.node, "hand_guard", None)
        voxel_margins = [] if getattr(guard, "voxel_only_stop", False) is True else None
        points = curve_samples(path, times=times, interpolation_margins=voxel_margins)
        if self.loaded and self.raised:
            # A view adjustment around a held pouch must leave every right
            # arm target fixed, including compensation and a resumed spline.
            right = np.asarray(points)[:, 7:14]
            if np.max(abs(right - right[0])) > 1e-6:
                raise ValueError("loaded camera motion would also move the right arm")
        # Prepare the geometric broad phase on a separate thread while the
        # independent MoveIt process checks the exact same command samples.
        pending = None
        if self.vision is not None and (
            self.transit or self.metric is not None or guard is not None
        ):
            pending = self.vision.prepare_sweep(points)
        if self.node.mock and getattr(self, "metric_projection", None) is not None:
            from active.sweep import RouteSweep

            project = self.metric_projection
            self.sweep = RouteSweep(
                project, {"base_from_chest": np.eye(4)}, points, self.loaded
            )
        try:
            self.request(
                "validate",
                phase=self.phase,
                loaded=self.loaded,
                raised=self.raised,
                points=points,
            )
        except ValueError as exc:
            if pending is not None:
                pending.cancel()
            if self.observer_trial and self.phase == "left_aim" and str(exc).startswith("left_aim collision:"):
                raise ObserverPathRejected(str(exc)) from exc
            raise
        if self.player.scene_resumes != epoch:
            return False
        if pending is not None:
            while not pending.done():
                self.player.wait(0.012)
                if self.player.scene_resumes != epoch:
                    pending.cancel()
                    return False
            self.sweep = pending.result()
            self.last_clear_log = None
            report("active_swept_volume", phase=self.phase, samples=self.sweep.samples)
        if guard is not None:
            guard.route = self.sweep
            if self.sweep is not None:
                self.sweep.times = np.asarray(times)
                if voxel_margins is not None:
                    self.sweep.voxel_margins = np.asarray(voxel_margins)
                self.sweep.held_observer = (self.hold_observer and self.transit
                                             and self.phase in HAND_TRANSITS)
                emit = vars(self.node).get("isaac_experiment_event")
                if emit is not None and self.phase == "carry_to_shelf":
                    import hashlib

                    sampled = np.asarray(points)
                    route_id = hashlib.sha256(sampled.tobytes()).hexdigest()
                    self.sweep.experiment_id = route_id
                    centers, rotations = self.sweep.parts
                    np.savez(self.node.grasp_folder / f"sweep-{route_id}.npz",
                             joints=sampled, optical=self.sweep.optical,
                             centers=centers, rotations=rotations, half=self.sweep.half,
                             voxel_rotation=self.sweep.voxel_rotation, voxel_half=self.sweep.voxel_half,
                             voxel_margin_m=self.sweep.voxel_margins,
                             components=self.sweep.components, seconds=self.sweep.times)
                    emit("checked_carry", route_id=route_id, samples=len(sampled),
                         duration_s=path.duration)
            # A new hand may enter while initial or replacement waypoints
            # are being validated. Treat a future collision as a pause here
            # too, before the first window, while preserving current vetoes.
            recoverable = self.transit and hand_transit(self, guard) and self.sweep is not None
            previous_polling = guard.polling_transit
            if recoverable:
                guard.polling_transit = True
            try:
                guard.check()
                if recoverable and guard.paused is True:
                    actual, velocity = self.player.feedback(observe=False)
                    self.checkpoint(self.player, actual, velocity)
                    return False
            finally:
                if recoverable:
                    guard.polling_transit = previous_polling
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
                correcting=getattr(path, "correcting", False),
                capture_sha256=self.capture,
                trace=trace,
                hand_boxes_mm=self.sweep.hand_envelope(self.raised, detailed=True)
                if self.sweep
                else [],
                keepout=self.obstacle.box if self.obstacle else None,
                duration_s=float(path.duration),
            )

        return True

    def plan_hand_detour(self, actual, guard, deadline):
        """Try local right-arm detours while the rolling controller stays held."""
        from tracking import MAX_LEAD
        from trajectory_profile import Profile

        if (not self.hand_remaining or self.phase not in ("carry_to_shelf", "right_approach")
                or self.loaded != (self.phase == "carry_to_shelf")):
            return None
        # Replace only a short prefix, then rejoin the unissued demonstration.
        # The empty approach retains every pickup knot, including the descent.
        join = min(3, len(self.hand_remaining)) - 1 if self.loaded else 0
        goal = self.hand_remaining[join]
        suffix = self.hand_remaining[join + 1:]
        if not guard.detour_ready():
            return None
        player = self.player
        latest = actual
        admissible = True

        def poll():
            nonlocal latest, admissible
            self.node.pump(0.006)
            latest, speed = player.feedback(observe=False)
            if player.grip is not None:
                player.grip.check(self.node.finger_sample)
            admissible = (admissible and time.monotonic() < deadline
                          and max(map(abs, speed[:-1])) <= 0.045
                          and np.max(abs(np.subtract(latest, actual))) <= 0.005
                          and self.vision.fresh_pair(synchronized=True)
                          and not self.vision.blocked(latest)
                          and guard.detour_ready())
            return False

        bounded = [max(lo, min(x, hi)) for x, (lo, hi) in zip(actual, self.node.limits)]
        if np.max(abs(np.subtract(bounded, actual))) > 0.0088:
            return None
        answer = self.planner.request(dict(
            op="hand_detour", q=bounded, goal=list(goal[7:14]), loaded=self.loaded,
            phase=self.phase, hand_bounds=guard.stable_hand["box"].tolist(),
            suffix=[list(q[7:14]) for q in suffix],
            trim=list(player.trim[:-1]), pouch_adjustment=self.pouch_adjustment, jaw_plane=self.jaw_plane,
        ), poll, timeout=9)
        poll()
        if not admissible:
            return None

        advance = answer.get("advance", 0)
        if type(advance) is not int or not 0 <= advance <= len(suffix) or (advance and not self.loaded):
            raise ValueError("invalid hand rejoin index")
        if advance:
            goal, suffix = suffix[advance-1], suffix[advance:]
        # Only preview candidates here. The regular Player still validates
        # the entire issued profile and checks the live veto before publish.
        start = (*actual[:-1], player.command[-1])
        for candidate in answer["candidates"]:
            if not admissible or deadline - time.monotonic() <= 7:
                break
            if not candidate or not np.array_equal(candidate[-1], goal[7:14]):
                raise ValueError("hand detour changed the requested endpoint")
            targets = self.targets("right", candidate, goal[-1]) + suffix
            if np.max(abs(np.subtract(player.trimmed(targets[0])[:7], actual[:7]))) > MAX_LEAD:
                continue
            if self.hold_observer:
                # Pin the observation arm to the measured brake pose, including trim.
                left = tuple(np.subtract(actual[:7], player.trim[:7]))
                targets = [left + tuple(q[7:]) for q in targets]
            commands = [player.trimmed(q) for q in targets]
            if self.hold_observer and np.max(abs(np.asarray(commands)[:, :7] - actual[:7])) > 1e-6:
                continue
            speed, finger_speed, rate = self.hand_rates
            profile = Profile(start, commands, speed, finger_speed, arm_rate=rate,
                              stop_at_knots=self.phase == "carry_to_shelf")
            times = []
            points = curve_samples(profile, times=times)
            pending = self.vision.prepare_sweep(points)
            while not pending.done() and admissible:
                poll()
            if not admissible:
                pending.cancel()
                return None
            sweep = pending.result()
            sweep.times = np.asarray(times)
            sweep.held_observer = self.hold_observer
            poll()
            if not admissible or guard.blocks_candidate(sweep, latest):
                continue
            try:
                self.planner.request(dict(
                    op="validate", q=bounded, phase=self.phase, loaded=self.loaded,
                    raised=False, points=points, pouch_adjustment=self.pouch_adjustment, jaw_plane=self.jaw_plane,
                ), poll, timeout=7)
            except ValueError as exc:
                if not str(exc).startswith(f"{self.phase} collision:"):
                    raise
                continue
            poll()
            if admissible and not guard.blocks_candidate(sweep, latest):
                report("hand_detour_checked", phase=self.phase, waypoints=len(targets),
                       rejoin=join + advance, retained=len(suffix))
                return targets, sweep
        report("hand_detour_unavailable", phase=self.phase, candidates=len(answer["candidates"]))
        return None

    def resume(self, remaining, *, correcting=False):
        if self.hand_detour is not None:
            path, self.hand_detour = self.hand_detour, None
            return path
        if not remaining:
            return remaining
        if self.grasp_test and self.phase in DIRECT_RIGHT:
            # Only the right controller receives these windows, including after a hold.
            left = tuple(self.player.command[:7])
            self.anchor = (*left, *self.anchor[7:])
            remaining = [(*left, *q[7:]) for q in remaining]
        if self.lift_guard is not None and self.phase in ("left_observe", "left_aim"):
            # Rebuild from the stopped left encoders, keeping every unissued
            # waypoint and the pinned right side. follow() validates it anew.
            return remaining
        # A hand hold does not invalidate the demonstrated order. Player has
        # already removed issued knots and will validate the new command curve.
        if (self.phase == "carry_to_shelf" and not correcting and self.loaded
                and getattr(self.node, "hand_guard", None) is not None):
            path = [self.player.command[7:14], *(q[7:14] for q in remaining)]
            revised = self.refine_carry(path)
            report("active_resume", phase=self.phase, strategy="REJOIN",
                   unissued=len(remaining), remaining=len(revised) - 1)
            return self.targets("right", revised[1:], remaining[-1][-1])
        # Unloaded transits and non-hand scene changes may need a new connection.
        # Contact, lift, withdrawal and servo steps must retain all unissued
        # knots. Player rebuilds and collision-checks those from player.command.
        left = self.phase in ("left_observe", "left_aim", "left_shelf_view", "natural_rest")
        transit = left or self.phase in (
            "taught_start",
            "carry_to_shelf",
            "return_wrist",
        )
        if (
            (self.obstacle is not None or getattr(self, "metric", None) is not None
             or getattr(self.node, "hand_guard", None) is not None)
            and self.phase == "right_approach"
            and not correcting
        ):
            # Preserve all remaining taught pickup knots. Only the spans
            # between them may be rerouted with the empty right arm.
            result = self.request(
                "approach",
                path=[list(q[7:14]) for q in remaining],
                trim=list(self.player.trim[:-1]),
            )
            report(
                "active_resume",
                phase=self.phase,
                strategy=result["strategy"],
                remaining=len(result["path"]) - 1,
            )
            return self.targets("right", result["path"][1:], remaining[-1][-1])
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
        returning = self.grasp_test and self.phase in ("return_wrist", "natural_rest")
        options = {}
        if returning:
            options["return_replan"] = True
        elif (self.phase == "carry_to_shelf" or self.obstacle is not None
              or getattr(self.node, "hand_guard", None) is not None):
            options["trim"] = self.player.trim[:-1]
        result = self.request(
            "connect",
            side=side,
            goal=list(goal),
            loaded=self.loaded,
            replan=returning or (self.phase == "carry_to_shelf" and self.obstacle is None),
            **options,
        )
        report(
            "active_resume",
            phase=self.phase,
            strategy=result["strategy"],
            remaining=len(result["path"]) - 1,
        )
        return self.targets(side, result["path"][1:], target[-1])

    def refine_carry(self, path, *, shelf_first=False):
        """Reconnect only to the inspection stop or the already registered goal."""
        trim = list(self.player.trim[:-1])
        for fraction in (1., *CARRY_TRIM_FRACTIONS):
            right = [value * fraction for value in trim[7:14]]
            try:
                result = self.request("refine", path=path, trim=[*trim[:7], *right],
                                      **({"shelf_first": True} if shelf_first else {}))
            except ValueError as exc:
                if not (self.grasp_test and self.loaded and any(trim[7:]) and fraction and pouch_hits_reference(exc)):
                    raise
                continue
            if fraction < 1.:
                self.player.trim[7:14] = right
                report("carry_trim_adapted", fraction=fraction, obstacle="reference_pouch")
            break
        if not self.node.mock and "strategy" in result:
            print(
                f"搬運路線已核對（{result['strategy']}），接著檢查補償後的實際指令。",
                flush=True,
            )
        return result["path"]

    def carry_progress(self, actual, remaining):
        # A settled stop earns another local solve only while the path is
        # advancing. Bound both oscillations and the total correction count.
        points = [actual[7:14], *(q[7:14] for q in remaining)]
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if self.carry_best is None or length < self.carry_best - 0.02:
            self.carry_best = length
            self.carry_stalls = 0
        else:
            self.carry_stalls += 1
        self.carry_slowdowns += 1
        report(
            "active_carry_progress",
            remaining_rad=round(length, 4),
            corrections=self.carry_slowdowns,
            stalls=self.carry_stalls,
        )
        if self.carry_stalls >= 2 or self.carry_slowdowns > 6:
            raise RuntimeError("carry tracking did not make sustained progress")

    def correct_tracking(self, waypoint, remaining, tool):
        """Recover at the buffered stop, outside the streaming control loop."""
        player = self.player
        key = tool.precision
        registered = self.node.precision_frames[key]
        brake_target = self.node.tip(waypoint)
        epoch = player.scene_resumes
        old_trim = tuple(player.trim[:-1])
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
        changed = old_trim != tuple(player.trim[:-1])
        if self.phase == "carry_to_shelf" and remaining:
            if self.descent_steps is not None and (
                player.grip is None
                or player.grip.hold is None
                or player.grip.lost is not None
            ):
                raise RuntimeError("cannot resume carry without stable contact")
            self.carry_progress(actual, remaining)
        if (
            self.descent_steps is not None
            and changed
            and (
                (self.phase == "carry_to_shelf" and self.registered_epoch == epoch)
                or (
                    self.phase == "seat_on_shelf"
                    and len(remaining) > self.descent_steps
                )
            )
        ):
            # A compensated final placement needs a new seat, exit and returns.
            # Never change the destination partway down the checked descent.
            self.anchor = waypoint
            raise ReplanPlacement
        if (remaining and self.phase == "right_approach"
                and getattr(self.node, "hand_guard", None) is not None):
            return self.resume(remaining)
        if remaining and self.phase == "carry_to_shelf":
            # Before registration a forecast cannot authorize descent. Repair
            # just the transit. Player still checks the rebuilt command spline.
            try:
                revised = self.refine_carry(
                    [actual[7:14], *(q[7:14] for q in remaining)]
                )
            except ValueError:
                if self.descent_steps is None:
                    raise
                self.anchor = waypoint
                raise ReplanPlacement from None
            if epoch != player.scene_resumes:
                return self.resume(remaining)
            return self.targets("right", revised[1:], remaining[-1][-1])
        return remaining

    def targets(self, side, waypoints, width):
        still = self.anchor
        right = still[7:14]
        if side == "left" and self.loaded:
            # Player will reapply trim. Keep the right controller at its
            # current command, including after a measured stop and resume.
            right = tuple(
                np.subtract(self.player.command[7:14], self.player.trim[7:14])
            )
        return [
            (tuple(q) + right if side == "left" else still[:7] + tuple(q)) + (width,)
            for q in waypoints
        ]

    def stage(self, phase):
        guard = getattr(self.node, "hand_guard", None)
        if guard is not None:
            guard.route = None
            guard.checked = None
            if self.auto_shelf is not None and guard.pose is not None:
                from active.shelf_stop import stationary_sweep

                # Only check the stationary boundary here. Movement still
                # requires validate() to install the full new profile.
                guard.route = stationary_sweep(self, guard.pose)
            guard.feeding = self.grasp_test and phase in ("taught_start", "right_approach", "grasp", "lift")
            guard.in_transit = phase in HAND_TRANSITS or self.grasp_test and phase in FOLLOW_THROUGH
            guard.observing = phase in ("left_observe", "left_aim") and not self.loaded
        self.sweep = None
        self.phase = phase
        self.node.stage = "bag1/" + phase
        report("stage", name=phase, packet=1)

    def move(self, phase, side, path, width=None, precision=None, dwell=0.40):
        if self.observer_trial and (phase not in ("left_observe", "left_aim") or side != "left" or self.loaded):
            raise RuntimeError("Only empty left observation and return are authorized")
        if self.lift_guard is not None:
            self.lift_guard.stop("Previous observer move did not settle")
        self.at_observer_stop = False
        self.stage(phase)
        player = self.player
        self.raised = side == "left"
        width = self.anchor[-1] if width is None else width
        pts = self.targets(side, path, width)
        if not pts:
            raise ValueError("empty active segment")
        if precision == "seat" and not (self.grasp_test and phase == "release_on_shelf"):
            self.node.precision_frames["seat"] = self.node.tip(pts[-1])
        if not self.node.mock and phase in ("left_observe", "left_aim") and not self.loaded:
            from active.lift import Lift

            if side != "left" or player.grip is not None or self.obstacle is not None:
                raise RuntimeError("Observer requires empty left-only motion and a clear route")
            self.lift_guard = Lift(player.command)
        guarded = self.lift_guard is not None
        guard = getattr(self.node, "hand_guard", None)
        if guarded and guard is not None:
            # Includes planning, braking and dwell between validated profiles.
            guard.in_transit = hand_transit(self, guard)
        self.transit = phase in TRANSITS or self.grasp_test and phase in FOLLOW_THROUGH
        try:
            if self.transit and self.obstacle is not None:
                pts = self.resume(pts)
            if self.grasp_test:
                self.sweep = guard.route
                guard.polling_transit = True
                player.follow_grasp_waypoints(pts, side)
            else:
                player.follow(pts)
            if guarded or self.grasp_test:
                if self.grasp_test:
                    guard.polling_transit = True
                actual = player.settled(pts[-1], dwell=dwell, precision=precision)
                self.lift_guard = None
                if self.grasp_test:
                    guard.set_hand_stop(False)
        finally:
            if self.grasp_test:
                guard.polling_transit = False
            if guarded and guard is not None:
                guard.in_transit = False
            self.transit = False
            self.sweep = None
            self.hand_goal = self.hand_detour = self.hand_remaining = None
        if not guarded and not self.grasp_test:
            options = {}
            if (phase == "lift" and side == "right" and self.auto_shelf is not None
                    and self.vision.carrying and guard is not None and guard.auto_resume
                    and guard.stop_only and guard.route is not None and player.grip is not None):
                options["lift_endpoint"] = True
            actual = player.settled(pts[-1], dwell=dwell, precision=precision, **options)
        self.anchor = pts[-1]
        if self.grasp_test and side == "left":
            # The observer holds its measured pose while the other arm moves.
            # Use that pose in the next collision check and hand sweep.
            self.anchor = (*actual[:7], *self.anchor[7:])
            player.command = (*actual[:7], *player.command[7:])
            player.brake_pose = player.command[:-1]
            player.trim[:7] = [0.] * 7
        self.at_observer_stop = (
            phase in ("left_observe", "left_aim") and not self.loaded
        )
        report("reached", name=phase, packet=1, positions=actual)
        return actual

    def move_return(self, phase, side, path, width=None):
        try:
            return self.move(phase, side, path[1:], width)
        except ValueError as exc:
            if not self.grasp_test or not str(exc).startswith(f"{phase} collision:"):
                raise
            reason = str(exc)
        # The next spline was rejected before transmission. Reconnect from
        # feedback in the scene that already includes the released pouch.
        if side == "left":
            self.player.settled(self.player.command, dwell=.25, hold_width=True)
        result = self.request("connect", side=side, goal=list(path[-1]), replan=True, return_replan=True)
        report("return_collision_replanned", phase=phase, side=side, reason=reason)
        return self.move(phase, side, result["path"][1:], width)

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

    def rest_after_rejected_view(self):
        """Re-use the settled measured pose after rejecting an unsent profile."""
        player = self.player
        before, speed = player.feedback()
        if max(map(abs, speed[:-1])) > 0.045:
            raise RuntimeError("Rejected observer profile while still moving")
        player.wait(0.35)
        actual, speed = player.feedback()
        if (max(map(abs, speed[:-1])) > 0.045
                or np.max(abs(np.subtract(before, actual))) > 0.005
                or np.max(abs(np.subtract(player.command[7:], actual[7:]))) > 0.025):
            raise RuntimeError("Observer rejection could not establish a stationary pose")
        self.request("validate", phase="left_aim", loaded=False, raised=True,
                     points=[list(actual)])
        player.command = (*actual[:7], *player.command[7:])
        player.brake_pose = player.command[:-1]
        self.anchor = (*actual[:7], *self.anchor[7:])
        self.lift_guard = None
        self.at_observer_stop = True

    def aim(self, index, goal):
        if np.allclose(goal, self.anchor[:7]):
            return True
        options = {"loaded": True} if self.loaded else {}
        mode = self.observer_trial
        if mode:
            options.update(replan=True, trim=list(self.player.trim[:-1]))
        try:
            proposal = self.request(
                "connect", side="left", goal=goal.tolist(), **options
            )
        except ValueError as exc:
            if mode and not str(exc).startswith("No checked observer connection"):
                raise
            report("view_rejected", index=index, reason=str(exc))
            return False
        if proposal["strategy"] != "DIRECT" and not mode:
            report("view_rejected", index=index, reason="indirect search motion")
            return False
        try:
            self.move("left_aim", "left", proposal["path"][1:])
        except ObserverPathRejected as exc:
            self.rest_after_rejected_view()
            report("view_rejected", index=index, reason=str(exc), settled=True)
            return False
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
        for index, goal in enumerate(candidate_views(observer, shelf_auto=self.auto_shelf is not None)):
            if index and self.coverage_hint is not None:
                masked = self.vision.carry_coverage(
                    goal, self.coverage_hint, self.player
                )
                if self.coverage_hint is not None and masked > 0.68:
                    report(
                        "view_rejected",
                        index=index,
                        reason="carry visibility",
                        masked=round(masked, 4),
                    )
                    continue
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
        refresh_start = False
        with ExitStack() as stack:
            if self.node.mock:
                from active.fixture import mock_input

                mock_input(self.folder, self.node.xml, self.rest)
                if os.environ.get("OPENARM_METRIC_REHEARSAL") == "1":
                    from active.fixture import metric_rehearsal

                    self.metric = metric_rehearsal(self, report)
            else:
                from active.vision import Cameras

                req = json.loads((self.folder / "request.json").read_text())
                from active.observer_trial import verify_mode

                verify_mode(req, self.observer_trial)
                self.shelf_stop = os.getenv("OPENARM_SHELF_STOP") == "1"
                if self.shelf_stop != ("shelf_stop" in req):
                    raise ValueError("Shelf-stop launch mismatch")
                if self.shelf_stop:
                    from active.shelf_stop import verify

                    auto = os.getenv("OPENARM_SHELF_AUTO") == "1"
                    self.grasp_test = os.getenv("OPENARM_GRASP_TEST") == "1"
                    verify(req, json.loads((self.folder / "plan.json").read_text()),
                           auto=auto, grasp=self.grasp_test)
                    if auto:
                        self.auto_shelf = req
                    guard = getattr(self.node, "hand_guard", None)
                    if guard is None or guard.any_hand or guard.require_3d:
                        raise ValueError("Shelf stop requires the route hand guard")
                    guard.stop_only = True
                    guard.auto_resume = auto
                    guard.grasp_test = self.grasp_test
                    report("shelf_stop_attached", matches=req["fixed_reference_matches"])
                refresh_start = require_start(
                    req, self.node.startup_pose, time.time_ns()
                )
                # The native handover may have needed alignment even when
                # both earlier camera samples were inside their limits.
                self.recovery_axes = set(player.recovery_axes).union(
                    req.get("support_recovery", {}).get("joints", {})
                )
                refresh_start = refresh_start or bool(self.recovery_axes)
                self.capture = req["capture_sha256"]
                self.vision = stack.enter_context(Cameras(self.node, self.folder, req))
                if self.observer_trial:
                    self.node.hand_guard.observing = True
                    self.vision.watch_wrist = True
                self.vision.ready(player)
                if req.get("perception") == "temporal3d":
                    from active.metric_lane import MetricLane

                    self.metric = MetricLane(self.capture, report)
            if getattr(self.node, "ros_only", False) is True:
                self.planner = stack.enter_context(
                    planning(self.folder, lambda: player.wait(0.02), container=True)
                )
            else:
                self.planner = stack.enter_context(planning(self.folder, lambda: player.wait(0.02)))
            if self.observer_trial:
                from active.observer_trial import observe_and_return

                if refresh_start or self.recovery_axes:
                    raise RuntimeError("Observer needs unchanged supported start")
                view = self.request("view")
                if "path" not in view or view.get("hand_lift_m", 0) < 0.08:
                    raise ValueError("No checked observation lift")
                return observe_and_return(self, view, report, survey_rgb=req.get("survey_rgb") is True)
            if not self.node.mock:
                aligned = align(player, self.planner, req, self.recovery_axes)
                if aligned:
                    self.recovery_axes.update(aligned)
                    self.anchor = self.rest = tuple(player.command)
                    refresh_start = True
            if refresh_start:
                view = self.request("recheck_start", rest=self.rest)
                self.coverage_hint = view.get("coverage_hint")
                report("supported_start_replanned", checks=view["state_checks"])
            else:
                view = self.request("view")
                if not self.node.mock:
                    self.coverage_hint = initial_coverage(self.folder, self.capture)
            if view.get("nominal_hold"):
                report(
                    "alternate_observer",
                    reason=view["nominal_hold"],
                    goal=view["path"][-1],
                )
            if "path" not in view or view["hand_lift_m"] < 0.08:
                raise ValueError("left observer unavailable")
            self.move("left_observe", "left", view["path"][1:])
            observer = np.asarray(view["path"][-1])
            if self.grasp_test and view.get("target") == "Full pouch and shelf view":
                report("wrist_observation_coverage", left=observer.tolist(), **view["projection"])
            elif self.auto_shelf is not None:
                from active.vision import shelf_observer

                observer = shelf_observer(observer)
                if not self.aim(0, observer):
                    raise ValueError("Raised shelf observation unavailable")
            self.observe_then_pick(observer)
            return True

    def observation_center(self, observer):
        """Skip a wrist sweep in a pose that will hide the planned carry."""
        hint = self.coverage_hint
        if self.vision is None or hint is None:
            return observer
        actual, _ = self.player.monitor()
        before = self.vision.carry_coverage(actual[:7], hint, self.player)
        if before <= 0.68:
            return observer
        for index, offset in enumerate(SHOULDER_OFFSETS, start=7):
            goal = observer.copy()
            goal[1] -= offset
            masked = self.vision.carry_coverage(goal, hint, self.player)
            if self.coverage_hint is None:
                break
            if masked <= 0.68 and self.aim(index, goal):
                report(
                    "active_visibility_first",
                    index=index,
                    before=round(before, 4),
                    predicted=round(masked, 4),
                    left=goal.tolist(),
                )
                return goal
        return observer

    def observe_then_pick(self, observer):
        # The taught pickup does not require a second search for the print.
        # Keep the raised view if both feeds and the carry forecast are usable.
        if (not self.node.mock and getattr(self.node, "hand_guard", None) is not None
                and self.vision is not None
                and (self.shelf_stop or isinstance(self.vision.project.wrist_rgb, dict))):
            if not self.grasp_test:
                observer = self.observation_center(observer)
            self.hold_observer = True
            self.node.hand_guard.require_3d = not self.shelf_stop
            self.vision.watch_wrist = self.vision.require_wrist = True
            self.selected = None
            report("hold_observer_for_taught_pickup", left=list(self.anchor[:7]))
            self.pick_and_place(observer)
            return
        center = self.observation_center(observer)
        if not self.seek(center):
            # The operator stocks the taught feed before READY. A missing
            # wrist print is not evidence that the assisted feed is empty.
            report("assisted_pickup_without_wrist_print", candidates_exhausted=True)
            if not np.allclose(self.anchor[:7], center):
                self.connect("left_observe", "left", center)
            if self.vision is not None:
                self.vision.watch_wrist = True
        self.pick_and_place(observer)

    def prepare_pickup(self, observer):
        """Reserve chest visibility with the empty right arm still at rest."""

        def forecast():
            while True:
                epoch = self.player.scene_resumes
                pickup = self.request("pickup")
                plan = self.transfer(preview=True)
                if epoch == self.player.scene_resumes:
                    return pickup, plan
                report("pickup_forecast_discarded", phase=self.phase)

        if self.vision is None:
            return forecast()
        vision = self.vision

        # Keep a margin below the live 72% interlock. Check the measured
        # result and replace BOTH previews whenever the observer moves.
        def coverage(left):
            fraction = vision.carry_coverage(left, plan, self.player)
            report(
                "chest_visibility_forecast", masked=round(fraction, 4), left=list(left)
            )
            return fraction

        plan, self.coverage_hint = self.coverage_hint, None
        if plan is None or coverage(self.player.monitor()[0][:7]) <= 0.68:
            pickup, plan = forecast()
        else:
            # A forecast from startup can rule out a blocked viewpoint, but
            # can never authorize the right arm. Re-solve after changing view.
            pickup = None
            report("active_view_before_forecast", phase=self.phase)
        if pickup is not None and coverage(self.player.monitor()[0][:7]) <= 0.68:
            if self.selected is None or self.wrist_score(0, "before_pickup") >= 0.36:
                return pickup, plan
            # A once reliable view degraded while planning. Reacquire from
            # the measured stop, then rebuild both right-arm forecasts.
            vision.watch_wrist = True
            if not self.seek(np.asarray(self.anchor[:7])):
                report("assisted_pickup_without_wrist_print", candidates_exhausted=True)
            pickup, plan = forecast()
            actual, _ = self.player.monitor()
            if coverage(actual[:7]) <= 0.68:
                return pickup, plan
        if self.hold_observer:
            raise ValueError("Raised observation obstructs carry coverage")
        for index, offset in enumerate(SHOULDER_OFFSETS, start=7):
            goal = np.array(self.anchor[:7])
            goal[1] = observer[1] - offset
            if coverage(goal) > 0.68 or not self.aim(index, goal):
                continue
            self.selected = None
            vision.watch_wrist = True
            vision.require_wrist = False
            confirmed = self.confirm_view(index)
            if not confirmed:
                # Search near the clear shoulder angle, not back in the
                # chest sight line. Never move the right arm during search.
                for j, delta in ((5, 0.16), (5, -0.16), (4, 0.20), (4, -0.20)):
                    nearby = goal.copy()
                    nearby[j] += delta
                    if (
                        coverage(nearby) <= 0.68
                        and self.aim(index, nearby)
                        and self.confirm_view(index)
                    ):
                        break
                else:
                    if not np.allclose(self.anchor[:7], goal) and not self.aim(
                        index, goal
                    ):
                        continue
                    report(
                        "assisted_pickup_without_wrist_print", candidates_exhausted=True
                    )
            pickup, plan = forecast()
            actual, _ = self.player.monitor()
            if coverage(actual[:7]) <= 0.68:
                return pickup, plan
        if pickup is None:
            # The startup hint has been consumed. It may suggest a better
            # view, but only a fresh forecast can rule out all viewpoints.
            return self.prepare_pickup(observer)
        raise ValueError("no checked left viewpoint preserves chest coverage for carry")

    def watch_after_lift(self, observer, plan):
        """At the lift stop, keep the loaded right arm still while correcting visibility."""
        p, vision = self.player, self.vision
        if not self.node.mock and vision is None:
            raise RuntimeError("live observer unavailable")
        start = np.asarray(self.anchor[:7]).copy()

        def inspect():
            deadline = time.monotonic() + 1.0
            while True:
                actual, velocity = p.monitor()
                if (
                    not self.loaded
                    or p.grip is None
                    or p.grip.hold is None
                    or p.grip.lost is not None
                ):
                    raise RuntimeError("cannot change view without a stable held pouch")
                if max(map(abs, velocity[:-1])) <= 0.045:
                    return actual
                if time.monotonic() >= deadline:
                    raise RuntimeError("right arm did not settle for view adjustment")
                p.wait(0.025)

        def coverage(left):
            if self.node.mock:
                # Exercise a second loss of wrist print after the payload is lifted.
                return 0.60
            return vision.carry_coverage(left, plan, p)

        inspect()
        score = self.wrist_score(0, "after_lift")
        masked = coverage(inspect()[:7])
        report(
            "loaded_view_check",
            score=score,
            masked=round(masked, 4),
            mock=self.node.mock,
        )
        if self.hold_observer:
            if not masked <= 0.68 or not vision.fresh_pair(synchronized=True):
                raise ValueError("Held observation lost coverage after lift")
            return plan
        if masked <= 0.68 and score >= 0.36:
            return plan

        # Never chase the pouch during an active trajectory or during contact.
        # Recheck the attached pouch in every candidate and commanded spline.
        goals = []
        for delta in (0.12, -0.12):
            goal = start.copy()
            goal[5] += delta
            goals.append(goal)
        for offset in (0.16, 0.20, 0.24, 0.28):
            goal = start.copy()
            goal[1] = observer[1] - offset
            if np.max(abs(goal - start)) <= 0.20:
                goals.append(goal)
        if vision is not None:
            vision.watch_wrist = True
        moved = False
        for index, goal in enumerate(goals, start=20):
            if np.allclose(goal, start) or coverage(goal) > 0.68:
                continue
            inspect()
            if not self.aim(index, goal):
                continue
            moved = True
            if self.confirm_view(index):
                break
        if not moved:
            if masked > 0.68:
                raise ValueError("no checked loaded observer with chest coverage")
            return plan
        # Any left-arm move changes both the carry and the return geometry.
        inspect()
        plan = self.transfer()
        actual = inspect()
        if coverage(actual[:7]) > 0.68:
            raise ValueError("loaded observer did not restore chest coverage")
        report("loaded_view_replanned", left=list(actual[:7]), slot=plan["slot_m"])
        return plan

    def register_pouch(self):
        from active.pouch import corrected_grasp

        self.stage("inspect_pouch")
        attempts = 0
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
            fresh_print = adjustment is not None and not self.node.mock
            if adjustment is None and self.grasp_test:
                # RGB trim is optional above the shelf. Opening still needs a fresh support check.
                adjustment = self.pouch_adjustment or [0., 0., 0.]
                report("taught_grasp_retained", phase=self.phase, reason="no measurable held print")
            if adjustment is None:
                attempts += 1
                report("held_print_unresolved", phase=self.phase, attempt=attempts)
                if attempts >= 3:
                    raise RuntimeError(
                        "held print unresolved after three fresh observations"
                    )
                print("維持夾持，自動重拍袋面。未確認前不下降。", flush=True)
                self.checkpoint(p, q, velocity, retry_print=True)
                continue
            if p.grip is None or p.grip.hold is None or p.grip.lost is not None:
                raise RuntimeError("lost grip during inspection")
            if self.vision is not None:
                project = self.vision.project
                if fresh_print and self.grasp_test:
                    self.jaw_plane = True
                project.bag = corrected_grasp(project.nominal, adjustment, jaw_plane=getattr(self, "jaw_plane", False))
                if fresh_print and hasattr(self.node, "show_grip"):
                    self.node.show_grip(project.bag, rgb_corrected=True)
                if self.auto_shelf is not None:
                    report("held_pouch_pose", capture_sha256=self.capture,
                           tip_from_pouch=project.bag.tolist())
            self.pouch_adjustment = adjustment
            if self.metric is not None:
                matched, _ = p.monitor()
                # The payload update changes the scene, even at a fixed
                # wrist pose. Keep the registration only at that same pose.
                if np.max(abs(np.subtract(q[7:14], matched[7:14]))) > 0.006:
                    continue
                epoch = p.scene_resumes
            self.registered_epoch = epoch
            report(
                "held_pouch_registered",
                epoch=epoch,
                mock=self.node.mock,
                depth_mm=round(1000 * adjustment[3], 2) if len(adjustment) == 4 else None,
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
            trim = tuple(self.player.trim[:-1])
            self.move("carry_to_shelf", "right", plan["carry"][1:])
            if self.registered_epoch == self.player.scene_resumes:
                if not self.grasp_test and trim != tuple(self.player.trim[:-1]):
                    raise ReplanPlacement
                return plan

    def placement_camera(self, fallback, push=None):
        phase = "held" if self.loaded else "placed"
        frame, source = observed_pouch_frame(self.node.current_pouch_track(), fallback, time.time_ns(), phase)
        chosen = self.request("placement_camera", frame=frame.tolist(), loaded=self.loaded, push=push)
        report("wrist_placement_view", phase=phase, source=source, adjusted=bool(chosen["path"]),
               before=chosen.get("before"), after=chosen.get("after"), target_count=chosen.get("target_count"))
        if chosen["path"]:
            self.move("left_shelf_view", "left", chosen["path"][1:], dwell=.30)
        return bool(chosen["path"])

    def reference_landing(self, plan):
        from active.pouch import corrected_grasp

        # The closing axis is fixed by the jaw. No image request or visual waypoint
        # adjustment is needed between the example carry and the descent.
        zero = [0., 0., 0.]
        try:
            landing = self.request("transfer", rest=self.rest, jaw_plane=True, pouch_adjustment=zero,
                                   trim=list(self.player.trim[:-1]), bottom_boxes=self.bottom_boxes)
        except ValueError as exc:
            report("reference_landing_retained", reason=str(exc))
            return plan
        self.pouch_adjustment, self.jaw_plane = zero, True
        if self.vision is not None:
            self.vision.project.bag = corrected_grasp(self.vision.project.nominal, zero, jaw_plane=True)
            self.node.show_grip(self.vision.project.bag)
        self.move("carry_to_shelf", "right", landing["carry"][1:])
        return landing

    def press(self, plan):
        from active.pouch import corrected_grasp

        self.stage("press")
        epoch = self.player.scene_resumes
        offset, eyes = None, []
        if self.vision is not None:
            from grasp_tracks import held_adjustment
            row = self.node.current_pouch_track() if hasattr(self.node, "current_pouch_track") else None
            offset = held_adjustment(row, self.vision.project.nominal, time.time_ns())
            if offset is not None:
                eyes = row["eyes"]
            else:
                offset = self.vision.held_pouch(self.player, timeout=1.15)
                eyes = ["chest"] if offset is not None else []
        if self.player.scene_resumes != epoch:
            offset = None
        reserved = plan.get("reference_press")
        answer = self.request("press", rest=self.rest, observed=offset,
                              reference_end=reserved["path"][-1] if reserved else None)
        if not answer["path"] and reserved:
            report("use_reserved_press", reason=answer.get("rejected", []))
            answer = {**{key: plan[key] for key in ("withdraw", "placed", "return_paths")}, **reserved}
        source = answer["source"]
        if source == "release_rgb":
            self.pouch_adjustment, self.jaw_plane = offset, True
            self.vision.project.bag = corrected_grasp(self.vision.project.nominal, offset, jaw_plane=True)
            self.node.show_grip(self.vision.project.bag, rgb_corrected=True)
        if answer["path"]:
            self.move("press", "right", answer["path"][1:], precision="seat", dwell=.35)
            plan = {**plan, **{key: answer[key] for key in ("withdraw", "placed", "return_paths")}}
        report("shelf_press", source=source, displacement_mm=answer["displacement_mm"],
               material_inward_mm=answer.get("material_inward_mm", 0.), observed=offset,
               applied=offset if source == "release_rgb" else None, eyes=eyes)
        return {**plan, "press_source": source}

    def transfer(self, *, preview=False, higher=False):
        # Re-solve from actual feedback once the pouch is lifted. An earlier
        # forecast has no authority to release or drive the controller.
        rise = self.placement_rise
        if higher:
            rise = next((r for r in SHELF_RISES if r > rise), SHELF_RISES[-1])
        minimum_rise = max(rise, SHELF_RISES[0])
        attempt = 0
        while True:
            try:
                if self.bottom_boxes:
                    observed = [*self.auto_shelf.get("obstacles", []), *self.node.current_shelf_boxes()]
                    self.bottom_boxes = [box for box in observed if any(
                        np.max(np.abs(np.subtract(box, before))) < .02 for before in self.bottom_boxes)]
                plan = self.request(
                    "transfer",
                    rest=self.rest,
                    preview=preview,
                    trim=list(self.player.trim[:-1]),
                    **({"bottom_boxes": self.bottom_boxes} if self.grasp_test else {}),
                    **({"rise_m": rise} if rise else {}),
                )
            except ValueError as exc:
                raised_geometry = rise and str(exc).startswith((
                    "no supported transfer:", "raised carry collision", "raised standoff transition collision",
                    "carry endpoint collision", "no checked connection:", "excessive carry repair",
                ))
                if not (self.grasp_test and self.loaded and
                        (pouch_hits_shelf(exc) or pouch_hits_reference(exc) or raised_geometry)):
                    if attempt:
                        raise
                    attempt += 1
                    continue
                larger = next((r for r in SHELF_RISES if r > rise), None)
                if larger is None:
                    # Preserve the grip and service hands/feedback while awaiting a feasible scene.
                    if not attempt:
                        report("awaiting_raised_shelf_path", rise_m=rise, reason=str(exc))
                    self.player.wait(.5)
                    if not preview and self.registered_epoch is not None:
                        self.register_pouch()
                    rise = minimum_rise
                    attempt += 1
                else:
                    rise = larger
                continue
            if rise:
                self.placement_rise = rise
                report("raised_shelf_crossing", **plan["raised_crossing"],
                       landing_gap_mm=plan["final_descent"]["modeled_gap_mm"])
            return plan

    def check_closure(self):
        """Recheck both measured and commanded finger sweeps in the new scene."""
        if self.obstacle is None and self.metric is None and not self.shelf_stop:
            return
        while True:
            actual, _ = self.player.monitor()
            width = max(self.player.command[-1], actual[-1])
            n = 1 + int(np.ceil(abs(width - PINCH) / 0.001))
            points = [
                [*q[:-1], w]
                for q in (actual, self.player.command)
                for w in np.linspace(width, PINCH, n)
            ]
            if (
                self.request(
                    "validate", points=points, phase="grasp", raised=False, loaded=False
                )
                is not None
            ):
                return

    def pick_and_place(self, observer):
        from active.shelf_stop import PlacementUpdate, check_reference

        p = self.player
        if self.grasp_test:
            pickup, plan = self.request("pickup"), None
        else:
            pickup, plan = self.prepare_pickup(observer)
        if not self.node.mock:
            if self.shelf_stop:
                if not self.grasp_test:
                    check_reference(plan)
                    self.vision.refresh()
                    if not self.vision.fresh_pair(synchronized=True):
                        raise ValueError("No synchronized raised RGB pair")
                    self.node.hand_guard.check()
                else:
                    self.player.monitor()
            else:
                from active.raised_check import confirm

                confirm(self, report)
            report("assisted_taught_pickup", pregrasp_trim=False)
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
        guard = self.node.hand_guard if self.grasp_test else None
        if guard is not None:
            self.sweep = guard.route
            self.transit = guard.in_transit = guard.polling_transit = True
        try:
            self.check_closure()
            width = p.close_at_pickup("package")
            self.anchor = (*self.anchor[:-1], width)
            p.settled(self.anchor, dwell=1.2, precision="pickup")
        finally:
            if guard is not None:
                self.transit = guard.in_transit = guard.polling_transit = False
        if p.grip is None or p.grip.hold is None:
            raise RuntimeError("no measured grip")
        if self.vision:
            self.vision.carrying = True
            if hasattr(self.node, "show_grip"):
                self.node.show_grip(self.vision.project.bag)
            if self.auto_shelf is not None:
                report("held_pouch_pose", capture_sha256=self.capture,
                       tip_from_pouch=self.vision.project.bag.tolist())
        self.move("lift", "right", [q[7:14] for q in self.pickup["lift"].targets])
        self.loaded = True
        if self.grasp_test:
            self.placement_camera(self.node.tip(self.anchor) @ self.vision.project.bag)
            plan = self.transfer(preview=True)
            check_reference(plan)
        try:
            plan = {**plan, "carry": self.refine_carry(plan["carry"])}
        except ValueError as exc:
            if self.grasp_test and (pouch_hits_shelf(exc) or pouch_hits_reference(exc)):
                plan = self.transfer(preview=True, higher=True)
                check_reference(plan)
            elif self.shelf_stop:
                raise
            else:
                # The proposed observation pose itself may now be obstructed.
                plan = self.transfer()
        if not self.grasp_test:
            plan = self.watch_after_lift(observer, plan)
        while True:
            plan = self.carry_and_seat(plan)
            try:
                if self.grasp_test:
                    plan = self.press(plan)
                self.release(plan)
                break
            except PlacementUpdate as update:
                from active.pouch import corrected_grasp

                if update.obstacle is not None:
                    self.bottom_boxes = [update.obstacle]
                self.pouch_adjustment = update.offset
                self.jaw_plane = self.jaw_plane or update.fresh_rgb
                self.vision.project.bag = corrected_grasp(self.vision.project.nominal, update.offset,
                                                         jaw_plane=self.jaw_plane)
                if update.fresh_rgb and hasattr(self.node, "show_grip"):
                    self.node.show_grip(self.vision.project.bag, rgb_corrected=True)
                self.registered_epoch = p.scene_resumes
                report("rechecking_measured_placement", adjustment=update.offset)
                plan = self.transfer()
        if self.grasp_test:
            released = self.node.tip(self.anchor) @ self.vision.project.bag
        self.move("withdraw_from_shelf", "right", plan["withdraw"][1:])
        if self.grasp_test:
            # The released pouch is a collision obstacle for the entire return.
            frame, source = observed_pouch_frame(self.node.current_pouch_track(), released, time.time_ns())
            plan = self.request("finish_seam", frame=frame.tolist(), rest=self.rest)
            self.vision.released = np.array(plan["placed"])
            report("placed_pouch_return_checked", source=source)
        else:
            self.request("placed", box=plan["placed"])
        self.move_return("return_wrist", "right", plan["return_paths"]["right"], .028 if self.grasp_test else None)
        if self.vision:
            self.vision.require_wrist = False
            self.vision.watch_wrist = False
        self.move_return("natural_rest", "left", plan["return_paths"]["left"])

    def carry_and_seat(self, plan):
        attempt = 0
        while True:
            down = plan["final_descent"]["waypoints"][1:]
            self.descent_steps = len(down)
            try:
                trim = tuple(self.player.trim[:-1]) if self.loaded else ()
                self.move("carry_to_shelf", "right", plan["carry"][1:])
                if self.loaded and self.grasp_test and self.pouch_adjustment is None:
                    if "raised_crossing" in plan:
                        self.player.trim[7:14] = [0.] * 7
                    plan = self.reference_landing(plan)
                    down = plan["final_descent"]["waypoints"][1:]
                    self.descent_steps = len(down)
                elif self.loaded and not self.grasp_test and self.registered_epoch != self.player.scene_resumes:
                    if "raised_crossing" in plan:
                        # The high transit ended. Register the pouch at the measured
                        # pose before solving the landing with its own reference.
                        self.player.trim[7:14] = [0.] * 7
                    plan = self.measured_placement()
                    down = plan["final_descent"]["waypoints"][1:]
                    self.descent_steps = len(down)
                elif self.loaded and not self.grasp_test and trim != tuple(self.player.trim[:-1]):
                    raise ReplanPlacement
                approach = plan["approach"][1:]
                if "raised_crossing" in plan:
                    # Move from the measured standoff to the neutral high pose before crossing.
                    self.player.trim[7:14] = [0.] * 7
                    approach = plan["approach"]
                self.move(
                    "seat_on_shelf",
                    "right",
                    approach + down,
                    precision="seat",
                    dwell=1.2,
                )
                return plan
            except ReplanPlacement:
                attempt += 1
                if attempt >= 3:
                    raise RuntimeError(
                        "tracking compensation did not stabilize"
                    ) from None
                report("active_tracking_replan", phase=self.phase, attempt=attempt)
                plan = self.transfer()
            except ValueError as exc:
                if not (self.grasp_test and self.loaded and (pouch_hits_shelf(exc) or pouch_hits_reference(exc))):
                    raise
                # A fresh command profile was rejected before transmission. Replan
                # from feedback with the same closed jaw, then register again at height.
                self.registered_epoch = None
                plan = self.transfer(higher=True)
            finally:
                self.descent_steps = None

    def release(self, plan):
        p = self.player
        from active.shelf_stop import RecheckRelease, confirm_release

        while True:
            self.stage("confirm_placement")
            actual = confirm_release(self, plan, report) if self.auto_shelf is not None else self.operator_release(p)
            p.check_seat(actual)
            if p.grip is None or p.grip.hold is None or p.grip.lost is not None:
                raise RuntimeError("no verified grip at release")
            try:
                self.open_at_shelf(p, plan, actual)
                return
            except RecheckRelease:
                p.release_epoch, p.seated = None, False
                self.vision.released = None
                report("placement_confirmation_revoked", phase=self.phase)

    def operator_release(self, p):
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
        return actual

    def open_at_shelf(self, p, plan, actual):
        if self.vision:
            self.vision.released = np.array(plan["placed"])
            # Keep the pouch in the hand projection until opening is verified.
            if self.auto_shelf is None:
                self.vision.carrying = False
        if self.grasp_test:
            p.release_epoch = p.scene_resumes
        else:
            self.loaded, p.grip = False, None
        p.seat_anchor = self.anchor
        p.seated = True
        report(
            "release_at_shelf", packet=1, pose_error=self.node.tip_error(actual, "seat")
        )
        actual = self.move(
            "release_on_shelf",
            "right",
            [actual[7:14] if self.grasp_test else self.anchor[7:14]],
            0.028,
            precision="seat",
            dwell=1.0,
        )
        if abs(actual[-1] - 0.028) > 0.0017:
            raise RuntimeError("opening not verified")
        if hasattr(self.node, "show_grip"):
            if self.grasp_test and self.vision is not None:
                self.node.show_grip(self.node.tip(actual) @ self.vision.project.bag, released=True)
            else:
                self.node.show_grip(None)
        self.node.fixture_width = None
        p.seated = False
        if self.vision:
            self.vision.carrying = False
        report("gripper_open_verified", packet=1, measured_finger_m=actual[-1])
