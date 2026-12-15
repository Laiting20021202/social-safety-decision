"""Rebuild a stopped transit only after fresh independent camera evidence."""

import time

import numpy as np

from active.hand_stop import HandStop
from active.open_seam import PHASES as OPEN_SEAM_PHASES


HAND_TRANSITS = ("taught_start", "right_approach", "carry_to_shelf", "return_wrist")


DIRECT_RIGHT = (*HAND_TRANSITS, "grasp", "lift", "seat_on_shelf", "press", "release_on_shelf", "withdraw_from_shelf", *OPEN_SEAM_PHASES)


def motion_state(node, state):
    """Report why a trajectory is held, independently of the hand-stop Bool."""
    publish = vars(node).get("isaac_motion_state")
    if publish:
        publish(state)


def hand_transit(task, guard):
    return task.phase in HAND_TRANSITS or (
        getattr(guard, "grasp_test", False) is True and task.phase in (*DIRECT_RIGHT, "left_shelf_view", "natural_rest", "inspect_pouch", "confirm_placement")
    ) or (
        task.phase in ("left_observe", "left_aim")
        and guard.stop_only is True and guard.auto_resume is True
        and guard.observing is True and task.lift_guard is not None
        and not task.loaded
    )


class LiftEndpoint:
    """Evidence from the final lift dwell only, never a moving or trim profile."""

    def __init__(self, player, route, actual):
        self.route = route
        self.anchor = tuple(actual)
        self.command = tuple(player.command)
        self.since = self.last = player.last_stamp

    def ready(self, stamp):
        return stamp - self.since >= 200_000_000

    def stable(self, player, actual, velocity):
        from grip import LOAD_BAND, MAX_CLOSING_SHAFT
        from tracking import MAX_LEAD

        grip = player.grip
        stamp, width, torque = player.node.finger_sample
        previous, self.last = self.last, player.last_stamp
        return (
            0 <= self.last - previous <= 240_000_000
            and grip is not None and grip.load_target is not None and grip.lost is None
            and grip.adjusting_since is None and grip.hold == self.command[-1]
            and tuple(player.command) == self.command
            and 0 <= time.time_ns() - player.last_stamp <= 240_000_000
            and abs(stamp - player.last_stamp * 1e-9) <= .24
            and grip.load_target - LOAD_BAND <= torque <= MAX_CLOSING_SHAFT
            and abs(width - self.anchor[-1]) <= .00065
            and np.max(np.abs(velocity[:-1])) <= .045
            and np.max(np.abs(np.subtract(actual[:-1], self.anchor[:-1]))) <= .005
            and np.max(np.abs(np.subtract(actual[:-1], player.brake_pose))) <= MAX_LEAD
        )


# A wrist rotating across the grasped item can hide chest landmarks for
# more than a second. Require continuously clear exposures across that gap.
VOXEL_CLEAR_NS = 1_800_000_000


class Clearance:
    def __init__(self, seconds=1, semantic_pairs=2):
        self.seconds = seconds
        self.semantic_pairs = semantic_pairs
        self.reset()

    def reset(self):
        self.since = None
        self.pairs = 0
        self.last = (0, 0)
        self.semantic = set()

    def update(self, now, stamps, semantic, blocked):
        if blocked:
            self.reset()
            return False
        if self.since is None:
            self.since = now
        if self.seconds == 0 and min(stamps) <= self.since:
            return False
        if not all(t > prev for t, prev in zip(stamps, self.last)):
            return False
        self.last = tuple(stamps)
        self.pairs += 1
        if self.since < semantic <= stamps[0]:
            self.semantic.add(semantic)
        return (
            self.pairs >= 6
            and (min(now, *stamps) if self.seconds > 1 else now) - self.since >= self.seconds * 1_000_000_000
            and len(self.semantic) >= self.semantic_pairs
            and (self.semantic_pairs == 0 or now - semantic <= 2_000_000_000)
        )

    def hand_clear_at_rest(self, guard, stopped, encoder_stamp, blocked):
        previous = guard.stopped_pose
        guard.confirm_hold(stopped)
        if guard.stopped_pose is None:
            self.reset()
            return False
        if previous is not guard.stopped_pose or self.since is None:
            self.since = encoder_stamp
        strict = getattr(guard, "voxel_gate", False) is True
        if (strict and guard.voxel_only_stop and previous is guard.stopped_pose and guard.present
                and blocked and not guard.conflict and not guard.stale):
            # An inference gap cannot grant clearance or erase a verified sample.
            return False
        if strict and (previous is not guard.stopped_pose or blocked or
                       (guard.present and not guard.voxel_only_stop)):
            self.pairs = 0
            self.since = encoder_stamp
            self.last = tuple(guard.clearance_stamps)
            return False
        if blocked:
            self.last = tuple(guard.clearance_stamps)
            return False
        # Both exposures must follow measured rest and each view's last threat.
        settled = self.since + 50_000_000
        if (encoder_stamp < settled or min(guard.clearance_stamps) <= settled
                or any(t <= old for t, old in zip(guard.clearance_stamps, self.last))):
            return False
        self.last = tuple(guard.clearance_stamps)
        self.pairs += 1
        if strict:
            # A repeated pair can never advance the count. An overlap or
            # unresolved hand outlasts a short landmark dropout.
            delay = VOXEL_CLEAR_NS if guard.voxel_hit or guard.voxel_seen else 250_000_000
            return self.pairs >= 3 and min(self.last) - self.since >= delay
        return True


def wait_clear(task, player, guard, report, *, feedback=None):
    gap = getattr(guard, "gap_hold", False) is True
    grasp_test = getattr(guard, "grasp_test", False) is True
    local = grasp_test and getattr(guard, "read_pair", None) is not None
    # Keep checking the held boundary while the next sweep is being built.
    stationary = local and task.sweep is None and guard.route is not None
    endpoint = getattr(guard, "lift_endpoint", None)
    if isinstance(endpoint, LiftEndpoint):
        if (task.phase != "lift" or task.transit
                or (task.sweep is not None and task.sweep is not endpoint.route)
                or not task.vision.carrying or guard.route is not endpoint.route
                or not guard.auto_resume or not guard.stop_only or gap):
            raise HandStop("Invalid lift endpoint hold")
        if feedback is None or not endpoint.stable(player, *feedback):
            raise HandStop("Lift not stationary at hand detection")
    else:
        endpoint = None
    if gap:
        if not guard.auto_resume or not (stationary or hand_transit(task, guard)):
            raise HandStop("Image hold outside transit")
    elif not stationary and endpoint is None and (
        (not local and not guard.polling_transit) or task.sweep is None or guard.route is not task.sweep
    ):
        raise HandStop("Hand hold outside validated transit")
    lift = getattr(task, "lift_guard", None) if stationary else None
    if not stationary and task.phase in ("left_observe", "left_aim"):
        # A short gap can arrive during a stationary validation or dwell.
        # No path can be issued here. A changed scene epoch invalidates
        # pending validation, and the next send still requires a new sweep.
        between = gap and guard.in_transit and task.transit
        if (not hand_transit(task, guard) or player.grip is not None
                or not (guard.polling_transit or between)
                or (task.sweep is not None and guard.route is not task.sweep)
                or (task.sweep is None and not between)):
            raise HandStop("No validated empty observer route")
        lift = task.lift_guard
    # Normal auto transits resume as soon as independent evidence is complete.
    # The exceptional stationary arm overlap keeps its full no-hand dwell.
    window = Clearance(5 if endpoint is not None else 0 if guard.auto_resume is True else 1,
                       semantic_pairs=0 if local else 2)
    report("hand_route_hold", phase=task.phase, observer_overlap=guard.observer_pause is not None,
           lift_endpoint=endpoint is not None, required_clear_s=window.seconds)
    if endpoint is not None:
        print("抬袋末端已停穩。保持夾持，等待雙鏡連續 5 秒無手並複核停穩。", flush=True)
    elif local and guard.feeding:
        print("給料暫停。等待腕鏡確認夾口路徑淨空，停穩後續走。", flush=True)
    elif gap:
        motion_state(task.node, "rgb_hold")
        report("hand_image_gap_hold", phase=task.phase, gaps=guard.gaps)
        print("偵手影像延遲，停止送出。等待雙鏡恢復、路線淨空及停穩後重新驗路。", flush=True)
    elif guard.observer_pause is not None:
        print("人手投影與固定觀察臂重疊，距離未明。暫停送出，等待雙鏡清場後重新驗路。", flush=True)
    else:
        print("人手可能進入後續路段。暫停送出，等待雙鏡重新確認後驗路。", flush=True)

    def obstructed():
        if guard.conflict is True or getattr(guard, "stale", False) is True:
            return True
        if not guard.present:
            return False
        if getattr(guard, "voxel_gate", False) is True:
            # The Isaac guard can revalidate its remaining swept volume with a
            # visible, freshly localized hand outside it.
            return not guard.voxel_only_stop or not guard.visible_clear(
                guard.route if stationary else task.sweep)
        if endpoint is not None or guard.observer_pause is not None:
            return True
        return guard.auto_resume is True and not guard.visible_clear(guard.route if stationary else task.sweep)

    deadline = float("inf") if grasp_test else time.monotonic() + 30
    stopped_since = None
    attempted = False
    gaps = getattr(guard, "gaps", 0)
    next_status = 0.
    while time.monotonic() < deadline:
        task.node.pump(0.02)
        actual, velocity = player.feedback(observe=False)
        if player.grip is not None:
            player.grip.check(task.node.finger_sample)
        if endpoint is not None and (guard.route is not endpoint.route
                                     or not endpoint.stable(player, actual, velocity)):
            raise HandStop("Lift pose or grip changed during hand hold")
        if not np.isfinite(velocity).all() or not np.isfinite(actual).all():
            raise HandStop("Invalid hold feedback")
        camera = task.vision
        if lift is not None:
            lift.check_scene(task, player, actual)
        else:
            if not camera.enabled or camera.blocked(actual):
                raise HandStop("Camera coverage lost during hand hold")
            if not camera.fresh_pair(synchronized=True) and not (local and guard.stale):
                raise HandStop("Camera coverage lost during hand hold")
        stopped = max(map(abs, velocity[:-1])) <= 0.045
        if (guard.auto_resume is True and task.phase == "carry_to_shelf" and task.loaded is True
                and (player.grip is None or player.grip.hold is None or player.grip.lost is not None)):
            raise HandStop("Carry grip not stable during hand hold")
        now = time.monotonic()
        if not stopped:
            stopped_since = None
        elif stopped_since is None:
            stopped_since = now
        if (not local and guard.auto_resume is True and getattr(guard, "stop_only", False) is True
                and endpoint is None and task.phase in ("right_approach", "carry_to_shelf")):
            guard.confirm_hold(stopped_since is not None and now - stopped_since >= .05)
        detour = None
        if (getattr(guard, "stop_only", False) is not True
                and guard.conflict is True and stopped_since is not None
                and now - stopped_since >= 0.45 and not attempted
                and guard.detour_ready() is True
                and task.phase in ("right_approach", "carry_to_shelf")
                and getattr(task, "hand_goal", None) is not None
                and deadline - now > 9):
            attempted = True
            detour = task.plan_hand_detour(actual, guard, deadline)
            if detour is not None:
                initial = actual
                actual, velocity = player.feedback(observe=False)
                targets, sweep = detour
                if (max(map(abs, velocity[:-1])) > 0.045
                        or np.max(abs(np.subtract(initial, actual))) > 0.005
                        or not camera.fresh_pair(synchronized=True)
                        or camera.blocked(actual)
                        or guard.blocks_candidate(sweep, actual)):
                    detour = None
        blocked = not stopped or obstructed()
        if guard.auto_resume is True and now >= next_status and not grasp_test:
            reason = ("等手臂停穩" if not stopped else "等影像更新" if guard.stale
                      else "手部風險未解除" if blocked else
                      f"淨空複核中，雙鏡 {window.pairs}/6，語意 {len(window.semantic)}/2")
            print(f"【暫停】{task.phase}　{reason}", flush=True)
            next_status = now + 1.
        if detour is None:
            if getattr(guard, "gaps", 0) != gaps or (local and guard.gap_hold and not gap):
                gaps, gap = guard.gaps, guard.gap_hold
                if gap:
                    motion_state(task.node, "rgb_hold")
                window.reset()
            if local and not gap and endpoint is None:
                guard.check()
                if guard.gap_hold or not window.hand_clear_at_rest(guard, stopped, player.last_stamp, obstructed()):
                    continue
            else:
                if local:
                    previous = guard.stopped_pose
                    guard.confirm_hold(stopped)
                    if previous is not guard.stopped_pose:
                        window.reset()
                    blocked = blocked or guard.stopped_pose is None
                strict_gap = local and gap and getattr(guard, "voxel_gate", False) is True
                if not window.update(time.time_ns(), guard.clearance_stamps if local else guard.last, guard.sam_stamp, blocked):
                    continue
                if strict_gap and min(window.last) - window.since < (
                        VOXEL_CLEAR_NS if guard.voxel_hit or guard.voxel_seen else 250_000_000):
                    continue
                guard.check()
                if obstructed() or getattr(guard, "gaps", 0) != gaps:
                    window.reset()
                    continue
            if not guard.present and endpoint is None and not grasp_test:
                guard.route = None
        else:
            task.hand_detour = targets
            guard.route = sweep
        guard.observer_pause = None
        guard.stopped_pose = None
        guard.gap_hold = guard.paused = False
        if getattr(guard, "voxel_only_stop", False):
            guard.revalidating_hand_clear = guard.present
        guard.checked = None
        if not grasp_test:
            task.sweep = None
        task.coverage_hint = None
        player.lease.resume = None
        # An empty lift never owns the right arm or finger. Encoder drift
        # there must not become a new command after a hand interruption.
        if endpoint is None:
            player.command = ((*actual[:7], *lift.fixed) if lift is not None
                              else (*actual[:-1], player.command[-1]))
            player.brake_pose = player.command[:-1]
        if guard.auto_resume is True:
            print(f"【淨空通過】{task.phase}　重新驗路，通過後按本段規劃速度續走。", flush=True)
        player.scene_resumes += 1
        motion_state(task.node, "rechecking")
        report(
            "hand_route_recheck",
            phase=task.phase,
            clear_seconds=round((min(window.last) - window.since) / 1e9, 3) if window.since else None,
            pairs=window.pairs,
            masks=len(window.semantic),
            hand_outside_route=guard.present is True,
            detour=detour is not None,
            epoch=player.scene_resumes,
        )
        if getattr(guard, "voxel_gate", False) is True:
            guard.voxel_hit = guard.voxel_seen = False
        return actual, velocity
    raise HandStop("Hand clearance not confirmed within 30 s")
