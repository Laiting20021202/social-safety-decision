"""Private planning process. Never connects to the controller graph or executes trajectories."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "single"), str(HERE)]
from planner import RETURN_PLANNER, RETURN_SPACING, TIP, Planning, dense, pose

from active.pouch import SHELF_RISES, corrected_grasp, pouch_bottom, pouch_hits_reference, pouch_hits_shelf, reference_bounds
from route import ARM, FINGER, JOINTS


def grasp_transform(record):
    return np.linalg.solve(
        record["precision"]["pickup"],
        pose(record["feed_rotation"], record["feed_center_m"]),
    )


def validate(task, points, phase, bag, *, raised=False, pickup_bag=None):
    if points.ndim != 2 or points.shape[1] != 15 or not 1 <= len(points) <= 15000:
        raise ValueError("invalid profile")
    if not np.isfinite(points).all():
        raise ValueError("non-finite profile")
    check = None
    if pickup_bag is not None:
        from active.obstacle import pouch_check

        check = pouch_check(task.req["chest"], task.rgb_obstacle)
    if raised:
        task.update(task.req["scene"], lift_buffer=0.020)
    try:
        for q in points:
            task.q.update(zip(JOINTS, q))
            if getattr(task, "seam_contact", None):
                from active.open_seam import update_contact
                update_contact(task, phase, task.fk("right", q[7:14], TIP))
            if not task.valid("right", q[7:14], bag, float(q[-1])):
                raise ValueError(f"{phase} collision: {task.failure}")
            if check and not check(task.fk("right", q[7:14], TIP) @ pickup_bag):
                raise ValueError(f"{phase} collision: carried_pouch/chest_rgb_obstacle")
    finally:
        if raised:
            task.update(task.req["scene"])
    return {"checked": len(points)}


def raised_carry_span(task, start, goal, bag, finger=None, via=()):
    """Lift above a blocked carry span, keep its horizontal trace and rejoin the clear endpoint."""
    start, goal = np.array(start), np.array(goal)
    if not all(task.valid("right", q, bag, finger) for q in (start, goal)):
        raise ValueError("carry endpoint collision " + task.failure)
    frames = [task.fk("right", q, TIP) @ bag for q in dense([start, *via, goal], spacing=.055)]
    bottoms = [pouch_bottom(frame) for frame in frames]
    inv_bag = np.linalg.inv(bag)
    for rise in SHELF_RISES:
        floor = max(bottoms[0], bottoms[-1]) + rise
        lifts = np.maximum(rise, floor - np.array(bottoms))
        up = np.linspace(0, lifts[0], int(np.ceil(lifts[0] / .005)) + 1)[1:-1]
        down = np.linspace(lifts[-1], 0, int(np.ceil(lifts[-1] / .005)) + 1)[1:]
        offsets = ([(frames[0], dz) for dz in up] + list(zip(frames, lifts))
                   + [(frames[-1], dz) for dz in down])
        path = [start]
        try:
            for frame, dz in offsets:
                target = frame.copy()
                target[2, 3] += dz
                q = task.ik(path[-1], target @ inv_bag)
                if np.max(abs(q - path[-1])) > .13:
                    raise ValueError("raised carry changed IK branch")
                path.append(q)
            path.append(goal)
            if np.max(abs(path[-2] - goal)) > .13:
                continue
            if not all(task.valid("right", q, bag, finger) for q in dense(path, .008)):
                continue
            crossing = path[1 + len(up):1 + len(up) + len(frames)]
            if all(pouch_bottom(task.fk("right", q, TIP) @ bag) >= floor - .003
                   for q in dense(crossing, .008)):
                return np.asarray(path)
        except ValueError:
            continue
    raise ValueError("no higher carry span for shelf/carried_pouch")


def fit_carry_height(task, path, bag, *, lower=True):
    """Keep taught orientations and order, using the entry and exit to set the carry height."""
    scene = task.req["scene"]
    frames = [task.fk("right", q, TIP) @ bag for q in path]
    bottoms = np.asarray([pouch_bottom(frame) for frame in frames])
    ceiling = max(bottoms[0], bottoms[-1])
    inverse = np.linalg.inv(bag)
    lo, hi = reference_bounds(scene)
    excess = np.maximum(0., bottoms - ceiling)

    def candidate(fraction):
        result = [np.asarray(path[0])]
        try:
            for q, frame, drop in zip(path[1:-1], frames[1:-1], excess[1:-1]):
                target = frame.copy()
                target[2, 3] -= fraction * drop
                half = np.abs(target[:3, :3]) @ [.020, .075, .100]
                center = target[:3, 3]
                if np.all(center + half > lo) and np.all(center - half < hi):
                    target[0, 3] = lo[0] - half[0] - .004
                moved = np.linalg.norm(target[:3, 3] - frame[:3, 3]) >= .001
                result.append(task.ik(q, target @ inverse) if moved else q)
        except ValueError:
            return None
        result = np.asarray([*result, path[-1]])
        if (np.linalg.norm(np.diff(result, axis=0), axis=1).sum() <= 6.
                and all(task.valid("right", q, bag) for q in dense(result, .010))):
            return result
        return None

    if not lower:
        return candidate(0.)
    low = candidate(1.)
    if low is not None:
        return low
    # A partially lowered path can clear a shelf lip that blocks a level crossing.
    # Keep a verified candidate and refine its peak to within one 5 mm lift increment.
    allowed, blocked = 0., 1.
    best = candidate(0.)
    while (blocked - allowed) * max(excess) > .005:
        amount = (allowed + blocked) / 2.
        trial = candidate(amount)
        if trial is None:
            blocked = amount
        else:
            best, allowed = trial, amount
    return best


def planned_connection(task, side, start, goal, carried=None, *, planner_id=None):
    if side == "right" and carried is not None and getattr(task, "req", {}).get("grasp_test") is True:
        line = np.asarray([start, goal])
        if all(task.valid(side, q, carried) for q in dense(line, .010)):
            return line
        if pouch_hits_reference(task.failure):
            # Try a front-side crossing at the current height before searching for greater clearance.
            proposed = np.asarray([start, (np.asarray(start) + goal) / 2, goal])
            front = fit_carry_height(task, proposed, carried, lower=False)
            if front is not None:
                return front
        if pouch_hits_shelf(task.failure):
            return raised_carry_span(task, start, goal, carried)
    errors = []
    options = {"planner_id": planner_id} if planner_id is not None else {}
    for _ in range(4):
        try:
            path = task.plan(side, start, goal, carried, **options)
            if not all(task.valid(side, p, carried) for p in dense(path, 0.010)):
                raise ValueError("interpolated collision " + task.failure)
            if np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)) > 6.0:
                raise ValueError("excessive detour")
            return path
        except ValueError as exc:
            errors.append(str(exc))
            if str(exc).startswith(("start collision", "goal collision")):
                break
    raise ValueError("no checked connection: " + str(errors))


def follow_knots(task, start, targets, bag, finger=None, *, shelf_first=False, raised_knots=None):
    """Keep the supplied order. Only search around a blocked span."""
    targets = np.asarray(targets, dtype=float)
    if (targets.ndim != 2 or targets.shape[1:] != (7,) or not 1 <= len(targets) <= 250
            or not np.isfinite(targets).all()):
        raise ValueError("invalid carry knots")
    path, repairs = [start], []
    first_blocked = None
    shelf_blocked = shelf_first
    for i, goal in enumerate(targets):
        # A blocked intermediate knot cannot be an IK/OMPL goal. Rejoin at
        # the first clear successor, never discard the requested endpoint.
        if i < len(targets) - 1 and not task.valid("right", goal, bag, finger):
            if getattr(task, "req", {}).get("grasp_test") is True and pouch_hits_shelf(task.failure):
                shelf_blocked = True
            if first_blocked is None:
                first_blocked = i
            continue
        if first_blocked is None and not shelf_blocked and all(
            task.valid("right", p, bag, finger) for p in dense([path[-1], goal], .010)
        ):
            path.append(goal)
            continue
        if shelf_blocked:
            blocked = range(i if first_blocked is None else first_blocked, i)
            span = raised_carry_span(task, path[-1], goal, bag, finger, [targets[j] for j in blocked])
            if raised_knots is not None:
                raised_knots.extend(j + 1 for j in blocked)
        else:
            span = planned_connection(task, "right", path[-1], goal, bag)
        if not all(task.valid("right", p, bag, finger) for p in dense(span, .010)):
            raise ValueError("carry reconnection collision " + task.failure)
        repairs.append([i if first_blocked is None else first_blocked, i])
        first_blocked = None
        shelf_blocked = False
        path.extend(span[1:])
    path = np.asarray(path)
    if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 6.0:
        raise ValueError("excessive carry repair")
    return path, repairs


def hand_detour(task, q, cmd, bag):
    """Plan against a snapshot of a persistent hand in the private MoveIt scene."""
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from planner import box

    goal = np.asarray(cmd["goal"], dtype=float)
    suffix = np.asarray(cmd["suffix"], dtype=float)
    bounds = np.asarray(cmd["hand_bounds"], dtype=float)
    phase = cmd["phase"]
    if (task.req.get("active") is not True or phase not in ("right_approach", "carry_to_shelf")
            or cmd["loaded"] is not (phase == "carry_to_shelf")
            or goal.shape != (7,) or not np.isfinite(goal).all()
            or (suffix.size and (suffix.ndim != 2 or suffix.shape[1] != 7
                                 or len(suffix) > 250 or not np.isfinite(suffix).all()))
            or bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0]) or np.max(abs(bounds)) > 2):
        raise ValueError("invalid hand detour")
    payload = bag if cmd["loaded"] else None
    start, finger = q[7:14], float(q[-1])

    def apply(obj):
        req = ApplyPlanningScene.Request()
        req.scene.is_diff = req.scene.robot_state.is_diff = True
        req.scene.world.collision_objects = [obj]
        if not task.call(ApplyPlanningScene, req).success:
            raise RuntimeError("cannot update hand in planning scene")

    def valid(point):
        return task.valid("right", point, payload, finger)

    # Match the sweep's interpolation allowance plus stationary hand padding.
    from active.sweep import SAMPLE_MARGIN
    margin = .035 + SAMPLE_MARGIN
    obj = box("active_stereo_hand", bounds.mean(0), bounds[1] - bounds[0] + 2 * margin)
    started = time.monotonic()
    apply(obj)
    try:
        if not valid(start):
            return {"candidates": [], "reason": "blocked_start"}
        # A hand can cover more than three carry knots. Never use an occupied
        # rejoin goal, skip pickup knots, or replace a blocked final endpoint.
        advance = 0
        if payload is not None:
            previous = goal
            for i, target in enumerate(suffix):
                if not all(valid(x) for x in dense([previous, target], .01)):
                    advance, goal = i + 1, target
                previous = target
        if not valid(goal):
            return {"candidates": [], "reason": "blocked_endpoint"}
        candidates = []
        midpoint = (start + goal) / 2
        # Keep the small joint offsets as alternatives for projection conflicts.
        for index, offset in ((0, -.18), (0, .18), (2, -.17), (2, .17), (3, -.15), (3, .15)):
            via = midpoint.copy()
            via[index] += offset
            if not task.limits[index, 0] <= via[index] <= task.limits[index, 1]:
                continue
            path = np.array([start, via, goal])
            if all(valid(x) for x in dense(path, .01)):
                candidates.append(path[1:].tolist())
        # OMPL may return a sparse candidate that fails the dense recheck.
        # Bound the search inside the RPC budget and keep polling on the client.
        for _ in range(4):
            if time.monotonic() - started >= 4.5:
                break
            try:
                path = task.plan("right", start, goal, payload)
            except ValueError as exc:
                if not str(exc).startswith(("OMPL ", "interpolated collision ")):
                    raise
                continue
            if len(path) == 2 and not advance:
                break
            if (np.linalg.norm(np.diff(path, axis=0), axis=1).sum() <= 6.
                    and all(valid(x) for x in dense(path, .01))):
                candidates.insert(0, path[1:].tolist())
                if len(path) == 2 or len(candidates) >= 2:
                    break
        return {"candidates": candidates, "advance": advance}
    finally:
        apply(CollisionObject(id=obj.id, operation=CollisionObject.REMOVE))


def empty_wrist_return(task, start, goal, *, planner_id=None):
    """Recheck the open-gripper aisle exit against today's stock and released pouch."""
    if task.req.get("grasp_test") and task.req["scene"].get("fixture") == "x9-b3-037":
        # Joint-space seeds from an accepted store return. The actual withdrawal
        # and rest poses come from the current request. MoveIt checks every span.
        path = np.array([start,
                         [.297781, 1.497844, -1.153936, 1.161994, .318533, .725672, .260692],
                         [.029807, .981160, -.539362, .668389, .152082, .390548, .051474],
                         goal])
        if all(task.valid("right", p, None, .028) for p in dense(path, RETURN_SPACING)):
            return path
    return planned_connection(task, "right", start, goal, planner_id=planner_id)


def check_return(task, q, rest, placed):
    """Temporarily add the placed bag. Validate both returns before pickup and again before release."""
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from planner import box

    def apply(obj):
        req = ApplyPlanningScene.Request()
        req.scene.is_diff = req.scene.robot_state.is_diff = True
        req.scene.world.collision_objects = [obj]
        if not task.call(ApplyPlanningScene, req).success:
            raise RuntimeError("cannot update release forecast")

    before = task.q.copy()
    if placed is not None:
        lo, hi = np.asarray(placed)
        apply(box("forecast", (lo + hi) / 2, hi - lo + 0.020))
    try:
        task.q[FINGER] = 0.028
        # The camera mount can graze the shelf between ordinary OMPL states.
        # Use the fine return profile when creating both unloaded paths too.
        planner_id = RETURN_PLANNER if task.req.get("grasp_test") is True else None
        right = empty_wrist_return(task, q, np.array(rest[7:14]), planner_id=planner_id)
        task.q.update(zip(ARM["right"], right[-1]))
        task.update(task.req["scene"], lift_buffer=0.020)
        left = planned_connection(
            task, "left", np.array([task.q[k] for k in ARM["left"]]), np.array(rest[:7]), planner_id=planner_id
        )
        return {"right": right.tolist(), "left": left.tolist()}
    finally:
        task.q = before
        if placed is not None:
            apply(CollisionObject(id="forecast", operation=CollisionObject.REMOVE))
        task.update(task.req["scene"])


def withdrawal(task, seat, bag, rest):
    """Retract the open jaws along the tool axis before planning the unloaded return."""
    tool = task.fk("right", seat, TIP)
    pouch = tool @ bag
    half = np.abs(pouch[:3, :3]) @ np.array([0.020, 0.075, 0.100])
    center = pouch[:3, 3]
    placed = [(center - half).tolist(), (center + half).tolist()]
    # Keep the empty fingers inside the intentional release contact region only
    # while opening and backing out. Reject moves that drive further into the bag.
    task.q[FINGER] = 0.028
    reasons = []
    for clearance in (0.12, 0.15, 0.18):
        try:
            path = [seat]
            for distance in np.linspace(0.01, clearance, 14):
                goal = tool.copy()
                goal[:3, 3] -= distance * tool[:3, 2]
                q = task.ik(path[-1], goal)
                if max(abs(q - path[-1])) > 0.26:
                    raise ValueError("withdrawal changed IK branch")
                path.append(q)
            for q in dense(path, spacing=0.012):
                if not task.valid("right", q, finger=0.028):
                    raise ValueError("withdrawal " + task.failure)
            back = check_return(task, path[-1], rest, placed)
            return {
                "withdraw": np.array(path).tolist(),
                "placed": placed,
                "return_paths": back,
            }
        except ValueError as exc:
            reasons.append(str(exc))
    raise ValueError("no clear open-hand withdrawal: " + str(reasons))


def reserve_press(task, plan, bag):
    """Seat just in front of the final slot and reserve a checked inward stroke before opening."""
    descent = np.asarray(plan["final_descent"]["waypoints"])
    end = descent[-1]
    deck = task.req["scene"]["deck_z_m"]
    last_tip = task.fk("right", end, TIP)
    limits = []
    for distance in (.024, .020, .016, .012, .008, .005):
        shifted = [descent[0]]
        try:
            for fraction, knot in zip(np.linspace(0., 1., len(descent))[1:], descent[1:]):
                goal = task.fk("right", knot, TIP).copy()
                goal[0, 3] -= fraction*distance
                goal[2, 3] += fraction*.008
                candidate = task.ik(shifted[-1], goal)
                if np.max(abs(candidate-shifted[-1])) > .22:
                    raise ValueError("different descent IK branch")
                shifted.append(candidate)
            first_tip = task.fk("right", shifted[-1], TIP)
            supported = first_tip @ bag
            # The gripper is still bearing the load at this end of the stroke.
            # Only the release end needs full seam support.
            if pouch_bottom(supported) - deck < .004:
                raise ValueError("insufficient clearance at start of press")
            # Check both descent and press, including their join, while still gripping.
            if not all(task.valid("right", j, bag) for j in dense([*shifted, end], .005)):
                raise ValueError(task.failure)
            return {**plan, "final_descent": {**plan["final_descent"], "waypoints": np.array(shifted).tolist()},
                    "reference_press": dict(path=[shifted[-1].tolist(), end.tolist()], source="reference_press",
                           displacement_mm=np.round(1000*(last_tip[:3, 3]-first_tip[:3, 3]), 2).tolist(),
                           material_inward_mm=round(1000*((last_tip @ bag)[0, 3]-supported[0, 3]), 2))}
        except ValueError as exc:
            limits.append([distance, str(exc)])
    return {**plan, "press_limits": limits}


def shelf_press(task, q, rest, bag, observed, reference_end=None):
    """Register the example's final inward movement to the current shelf and jaw pose."""
    steps = {step["name"]: step["q"][-1] for step in task.record()["segments"]}
    relative = np.linalg.solve(task.fk("right", steps["seat"], TIP), task.fk("right", steps["press"], TIP))
    start = q[7:14]
    tool = task.fk("right", start, TIP)
    reference = task.fk("right", reference_end, TIP) if reference_end is not None else tool @ relative
    cells = {tuple(cell) for cell in task.req["deck_cells"]}
    nominal = grasp_transform(task.record())
    candidates = []
    if observed is not None:
        fitted = corrected_grasp(nominal, observed, jaw_plane=True)
        # A different pinch height or angle changes the wrist pose needed to put
        # the actual pouch into the same registered shelf slot.
        target = task.seat_pose(reference @ bag)
        inv = np.linalg.inv(fitted)
        for retreat in (0., .003, .006):
            placed = target.copy()
            placed[0, 3] -= retreat
            candidates.append(("release_rgb", placed @ inv, fitted))
    if reference_end is None:
        candidates.append(("reference_press", task.seat_pose(reference @ bag) @ np.linalg.inv(bag), bag))
    before = task.q.copy()
    rejected = []
    for source, goal, payload in candidates:
        try:
            end = task.ik(start, goal)
            if np.max(np.abs(end-start)) > .22:
                raise ValueError("press exceeds local IK branch")
            frame = task.fk("right", end, TIP) @ payload
            material_dx = 1000*(frame[0, 3]-(tool @ payload)[0, 3])
            if reference_end is not None and material_dx < 4:
                raise ValueError("correction consumed the inward stroke")
            if not task.supported_pose(frame, cells) or not .002 <= pouch_bottom(frame)-task.req["scene"]["deck_z_m"] <= .006:
                raise ValueError("final seam outside surveyed support")
            if not all(task.valid("right", v, payload, float(q[-1])) for v in dense([start, end], .004)):
                raise ValueError("press sweep: " + task.failure)
            exit_plan = withdrawal(task, end, payload, rest)
            return dict(**exit_plan, path=[start.tolist(), end.tolist()], source=source, material_inward_mm=round(material_dx, 2),
                        displacement_mm=np.round(1000*(goal[:3, 3]-tool[:3, 3]), 2).tolist())
        except ValueError as exc:
            rejected.append(str(exc))
        finally:
            task.q = before.copy()
    # The preceding descent already included a checked seat, opening and withdrawal.
    return dict(path=[], source="checked_seat", displacement_mm=[0., 0., 0.], rejected=rejected)


def checked_transfer(task, rest, start=None, *, bag=None, rise_m=0., measured=None, grip_yaw=None):
    plan = _checked_transfer(task, rest, start, bag=bag, rise_m=rise_m, measured=measured, grip_yaw=grip_yaw)
    if (start is None and getattr(task, "req", {}).get("grasp_test") is True
            and plan.get("carry_reference") and plan.get("carry")):
        if bag is None:
            bag = grasp_transform(task.record())
        path = np.asarray(plan["carry"])
        if measured is not None:
            path[0] = measured
        adapted = fit_carry_height(task, path, bag)
        if adapted is not None:
            deck = task.req["scene"]["deck_z_m"]
            def peak(route):
                return round(1000 * (max(pouch_bottom(task.fk("right", q, TIP) @ bag)
                                         for q in dense(route, .035)) - deck), 2)
            plan["carry_height"] = dict(original_peak_mm=peak(path), selected_peak_mm=peak(adapted))
            plan["carry"] = adapted.tolist()
    return plan


def _checked_transfer(task, rest, start=None, *, bag=None, rise_m=0., measured=None, grip_yaw=None):
    """Reject individual candidates without leaking an open jaw or forecast obstacle."""

    def verify_exit(seat, bag):
        before = task.q.copy()
        try:
            return withdrawal(task, seat, bag, rest)
        finally:
            task.q = before

    def connect(side, start, goal, carried):
        return planned_connection(task, side, start, goal, carried)

    options = dict(start=start, verify_exit=verify_exit, connect=connect, tip_from_bag=bag)
    if grip_yaw is not None:
        options["grip_yaw"] = grip_yaw
    if not rise_m:
        return task.transfer(**options)
    if not task.req.get("grasp_test") or rise_m not in SHELF_RISES:
        raise ValueError("invalid raised grasp-test transfer")
    # The taught lift bias applies only as far as the high outside standoff.
    # The landing, exit and returns use a new reference at that measured boundary.
    transit_trim = getattr(task, "command_trim", None)

    def verify_carry(path):
        origin = np.array(path[0] if measured is None else measured)
        path = np.array([origin, *path[1:]])
        front = path[-1]
        if transit_trim is not None:
            commanded = np.vstack((origin, np.clip(path[1:] + transit_trim[:7], *task.limits[:7].T)))
            biased = commanded[-1]
            for point in dense([biased, front], spacing=.008):
                if not task.valid("right", point, bag):
                    raise ValueError("raised standoff transition collision " + task.failure)
        else:
            commanded = path
        # The controller starts at feedback, not at feedback plus a second copy of the trim.
        curves = [path, commanded] if transit_trim is not None else [path]
        if not all(task.valid("right", point, bag) for curve in curves for point in dense(curve, spacing=.010)):
            if not pouch_hits_shelf(task.failure):
                raise ValueError("raised carry collision " + task.failure)
            try:
                task.command_trim = transit_trim
                return follow_knots(task, origin, path[1:], bag, task.q[FINGER])
            finally:
                task.command_trim = None
        return path, []

    try:
        task.command_trim = None
        return task.transfer(**options, rise_m=rise_m, verify_carry=verify_carry)
    finally:
        task.command_trim = transit_trim


def forecast_transfer(task, rest, *, bag=None):
    plan = checked_transfer(task, rest, bag=bag)
    if not (task.req.get("grasp_test") and
            (pouch_hits_shelf(plan.get("hold", [])) or pouch_hits_reference(plan.get("hold", [])))):
        return plan
    if bag is None:
        bag = grasp_transform(task.record())
    for rise in SHELF_RISES:
        try:
            plan = checked_transfer(task, rest, bag=bag, rise_m=rise)
        except ValueError as exc:
            plan = dict(hold=[str(exc)])
        if "hold" not in plan:
            break
    return plan


def route(task, cmd):
    """Scope controller-order compensation to one planning request."""
    if (isinstance(getattr(task, "req", None), dict) and "shelf_stop" in task.req
            and cmd["op"] == "hand_detour"):
        raise ValueError("No hand detour in shelf-stop mode")
    if isinstance(getattr(task, "req", None), dict) and "attended_observer" in task.req and (
        (cmd["op"] not in ("view", "validate") and not (
            task.req.get("survey_rgb") is True and cmd["op"] == "connect"
            and cmd.get("side") == "left"
        )) or cmd.get("loaded") or
        (cmd["op"] == "validate" and (cmd.get("phase") not in ("left_observe", "left_aim")
                                    or not cmd.get("raised")))
    ):
        raise ValueError("Invalid operation in observer trial")
    if "temporal_scene" in cmd:
        from active.metric import sync_scene

        sync_scene(task, cmd["temporal_scene"])
    elif "temporal_stamp" in vars(task):
        raise ValueError("missing Temporal scene on subsequent request")
    if "rgb_obstacle" in cmd:
        from active.obstacle import sync_obstacle

        sync_obstacle(task, cmd["rgb_obstacle"])
    if cmd["op"] not in ("refine", "transfer", "connect", "approach", "hand_detour"):
        return solve(task, cmd)
    from tracking import MAX_LEAD

    trim = np.array(cmd.get("trim", [0.0] * 14), dtype=float)
    if (
        trim.shape != (14,)
        or not np.isfinite(trim).all()
        or np.max(abs(trim)) > MAX_LEAD + 1e-9
    ):
        raise ValueError("invalid joint compensation")
    try:
        # Controller order is left then right. MoveIt's NAMES is right then left.
        task.command_trim = np.r_[trim[7:], trim[:7]] if np.any(trim) else None
        return solve(task, cmd)
    finally:
        task.command_trim = None


def check_recorded_rest(task, points):
    """Query actual collision geometry through the same bounded inward rest sweep."""
    from planner import NAMES
    from route import ACTIVE_MAX_OFFSET, active_rest_target

    if points.ndim != 2 or points.shape[1] != 15 or not 2 <= len(points) <= 40 or not np.isfinite(points).all():
        raise ValueError("invalid recorded support sweep")
    limits = np.array([task.limits[NAMES.index(name)] for name in JOINTS])
    lower, upper = limits.T
    start, end = points[0], points[-1]
    target = np.asarray(active_rest_target(start[:-1], limits[:-1]))
    changed = np.flatnonzero(end != start)
    if (len(changed) == 0 or any(i == 14 for i in changed)
            or not (max(changed) < 7 or min(changed) >= 7)
            or not np.allclose(end[changed], target[changed], atol=1e-10, rtol=0.)
            or np.any(points < np.minimum(start, end) - 1e-10)
            or np.any(points > np.maximum(start, end) + 1e-10)
            or np.any(points[:, :-1] < lower[:-1] - ACTIVE_MAX_OFFSET)
            or np.any(points[:, :-1] > upper[:-1] + ACTIVE_MAX_OFFSET)):
        raise ValueError("invalid inward correction for recorded start")
    saved = task.q.copy()
    try:
        task.q.update(zip(JOINTS, np.clip(start, lower, upper)))
        state = task.state("right", [task.q[name] for name in ARM["right"]])
        for measured in points:
            geometry = task.q | dict(zip(JOINTS, measured))
            state.joint_state.position = [float(geometry[name]) for name in NAMES]
            if not task.check_state(state):
                raise ValueError("Recorded support sweep collision: " + task.failure)
    finally:
        task.q = saved
    return {"checked": len(points)}


def solve(task, cmd):
    q = np.array(cmd["q"], dtype=float)
    if q.shape != (15,) or not np.isfinite(q).all():
        raise ValueError("bad measured joint state")
    task.q.update(zip(JOINTS, q))
    op = cmd["op"]
    if op == "recorded_validate":
        if task.req.get("recorded_isaac_motion") is not True:
            raise ValueError("Recorded playback requires the selected Isaac workcell")
        from geometry import rigid

        points = np.asarray(cmd["points"], dtype=float)
        bag = rigid(cmd["pouch_in_tool"]) if cmd.get("pouch_in_tool") is not None else None
        placed = cmd.get("placed_pouch")
        if getattr(task, "recorded_placement", None) != placed:
            from moveit_msgs.msg import CollisionObject
            from moveit_msgs.srv import ApplyPlanningScene
            from planner import box

            change = ApplyPlanningScene.Request()
            change.scene.is_diff = change.scene.robot_state.is_diff = True
            if placed is None:
                obj = CollisionObject(id="recorded_placed_pouch", operation=CollisionObject.REMOVE)
            else:
                lo, hi = np.asarray(placed)
                obj = box("recorded_placed_pouch", (lo + hi) / 2., hi - lo)
            change.scene.world.collision_objects = [obj]
            if not task.call(ApplyPlanningScene, change).success:
                raise ValueError("MoveIt refused the recorded placed pouch")
            task.recorded_placement = placed
        if cmd["phase"] == "supported_home":
            return check_recorded_rest(task, points)
        if cmd["phase"] == "withdraw_from_shelf":
            # The archive uses the original release corridor, where the open
            # jaws are adjacent to the pouch. Keep the retreat outward.
            first = task.fk("right", points[0, 7:14], TIP)
            axis = first[:3, 2]
            progress = np.array([-(task.fk("right", q[7:14], TIP)[:3, 3] - first[:3, 3]) @ axis
                                 for q in points])
            if np.any(progress < -.005):
                raise ValueError("Recorded withdrawal enters the release region again")
        return validate(task, points, cmd["phase"], bag)
    if op == "fixed_validate":
        if "fixed_obstacles" not in task.req:
            raise ValueError("Fixed validation requires the measured physical workcell")
        from geometry import rigid

        bag = rigid(cmd["pouch_in_tool"]) if cmd.get("pouch_in_tool") is not None else None
        placed = cmd.get("placed_pouch")
        if placed is not None:
            if task.req["fixed_obstacles"].get("placed_fixed_pouch") != placed:
                task.req["fixed_obstacles"]["placed_fixed_pouch"] = placed
                task.update(task.req["scene"])
        elif task.req["fixed_obstacles"].pop("placed_fixed_pouch", None) is not None:
            task.update(task.req["scene"])
        return validate(task, np.asarray(cmd["points"]), cmd["phase"], bag)
    if op == "transfer" and "bottom_boxes" in cmd and task.req.get("grasp_test"):
        boxes = cmd.get("bottom_boxes", [])
        if boxes != getattr(task, "bottom_boxes", []):
            task.bottom_boxes = boxes
            task.update(task.req["scene"])
    if op == "support_sweep":
        from active.recovery import check_sweep

        return check_sweep(task, q, cmd["goal"])
    adjustment = cmd.get("pouch_adjustment")
    if adjustment is not None and len(adjustment) == 4 and not task.req.get("grasp_test"):
        raise ValueError("Normal-depth trim requires the registered workstation grasp")
    jaw_plane = cmd.get("jaw_plane", False)
    if jaw_plane and not task.req.get("grasp_test"):
        raise ValueError("Jaw-plane registration requires the workstation grasp")
    bag = corrected_grasp(grasp_transform(task.record()), adjustment, jaw_plane=jaw_plane)
    if op == "press" and task.req.get("grasp_test") is True:
        return shelf_press(task, q, cmd["rest"], bag, cmd.get("observed"), cmd.get("reference_end"))
    if op == "placement_camera" and task.req.get("grasp_test") is True:
        return task.placement_camera(q, np.asarray(cmd["frame"]), bag if cmd.get("loaded") else None, cmd.get("push"))
    if op == "open_seam" and task.req.get("grasp_test") is True:
        from active.open_seam import plan_open_seam
        return plan_open_seam(task, q, cmd["frame"], preview=bool(cmd.get("preview")))
    if op == "finish_seam" and task.req.get("grasp_test") is True:
        from active.open_seam import finish_seam
        return finish_seam(task, q, cmd["frame"], cmd["rest"])
    if op == "view":
        return task.view()
    if op == "view_pose":
        # Optical target comes from a calibrated camera mount, never an object
        # ground-truth pose. Return a checked path; this worker cannot actuate.
        from planner import HAND

        target = np.asarray(cmd["hand_pose"], dtype=float)
        if (
            target.shape != (4, 4)
            or not np.isfinite(target).all()
            or not np.allclose(target[3], [0, 0, 0, 1])
            or not np.allclose(target[:3, :3].T @ target[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(target[:3, :3]), 1.0, atol=1e-6)
        ):
            raise ValueError("Invalid observer hand pose")
        goal = task.ik(q[:7], target, side="left", link=HAND)
        return solve(task, dict(cmd, op="connect", side="left", goal=goal.tolist()))
    if op == "recheck_start":
        rest = np.asarray(cmd["rest"], dtype=float)
        if (
            rest.shape != q.shape
            or not np.isfinite(rest).all()
            or np.max(abs(q[:-1] - rest[:-1])) > 0.025
            or abs(q[-1] - rest[-1]) > 0.002
        ):
            raise ValueError("support moved again during startup")
        view = task.view()
        if "path" not in view:
            return view
        before = task.q.copy()
        try:
            task.q.update(zip(ARM["left"], view["path"][-1]))
            pickup = task.pickup()
            if "hold" in pickup:
                raise ValueError("new start has no checked pickup")
            forecast = forecast_transfer(task, rest.tolist(), bag=bag)
            descent = forecast.get("final_descent", {})
            returns = forecast.get("return_paths", {})
            if (
                "hold" in forecast
                or "hold" in descent
                or not descent.get("waypoints")
                or not forecast.get("withdraw")
                or not all(returns.get(k) for k in ARM)
            ):
                raise ValueError("new start has no complete placement and return")
            if forecast.get("carry") and forecast.get("approach"):
                # This is a visibility estimate only. Never return a pickup
                # or an executable placement from the hypothetical left pose.
                view = {
                    **view,
                    "coverage_hint": {
                        "carry": forecast["carry"],
                        "approach": forecast["approach"],
                        "final_descent": {"waypoints": descent["waypoints"]},
                    },
                }
            return view
        finally:
            task.q = before
    if op == "pickup":
        return task.pickup()
    if op == "approach":
        targets = np.asarray(cmd["path"], dtype=float)
        if (
            targets.ndim != 2
            or targets.shape[1] != 7
            or not 1 <= len(targets) <= 250
            or not np.isfinite(targets).all()
        ):
            raise ValueError("invalid pickup reconnection")
        # Never skip a pickup knot or move the left observer to clear a span.
        path = [q[7:14]]
        rerouted = False
        for goal in targets:
            segment = planned_connection(task, "right", path[-1], goal)
            rerouted |= len(segment) > 2
            path.extend(segment[1:])
        return {
            "path": np.asarray(path).tolist(),
            "strategy": "REPLAN" if rerouted else "REBUILD",
        }
    if op == "validate":
        seam = getattr(task, "seam_contact", None)
        if seam:
            from active.open_seam import update_contact
            observed = cmd.get("placed_observation")
            actual_tip = task.fk("right", q[7:14], TIP)
            # Commit progress only from measured joints. A checked spline can
            # still be interrupted by a hand before reaching its endpoint.
            at = "seat_lower_seam" if cmd["phase"] == "release_lower_seam" else cmd["phase"]
            update_contact(task, at, actual_tip, np.asarray(observed) if observed is not None else None)
            committed = dict(seam)
        try:
            return validate(
                task, np.asarray(cmd["points"]), cmd["phase"], bag if cmd["loaded"] else None,
                raised=cmd["raised"],
                pickup_bag=bag if cmd.get("rgb_obstacle") is not None and cmd["phase"] in ("grasp", "lift") else None,
            )
        finally:
            if seam:
                task.seam_contact = committed
                if (committed["bin"], committed.get("fingers")) != (seam["bin"], seam.get("fingers")):
                    committed["bin"] = None
                    update_contact(task, "stationary", actual_tip)
    if op == "refine":
        # First point is the old start, never a destination after a pause.
        seed = np.asarray(cmd["path"], dtype=float)
        if seed.ndim != 2 or seed.shape[1:] != (7,) or not np.isfinite(seed).all():
            raise ValueError("missing carry proposal")
        path, repairs = follow_knots(task, q[7:14], seed[1:], bag, float(q[-1]),
                                    shelf_first=cmd.get("shelf_first") is True and task.req.get("grasp_test") is True)
        return dict(path=path.tolist(), repaired_spans=repairs,
                    strategy="REPLAN" if repairs else "DIRECT" if len(path) == 2 else "REFINED")
    if op == "transfer":
        options = {}
        if jaw_plane:
            measured_orientation = np.asarray(task.record()["precision"]["seat"]) @ bag
            options["grip_yaw"] = float(np.arctan2(measured_orientation[1, 0], measured_orientation[0, 0]))
        if cmd.get("rise_m"):
            options.update(rise_m=cmd["rise_m"], measured=q[7:14])
        elif cmd.get("preview") and task.req.get("grasp_test") is True:
            options["measured"] = q[7:14]
        answer = checked_transfer(
            task, cmd["rest"], None if cmd.get("preview") else q[7:14], bag=bag,
            **options
        )
        if "hold" in answer or "waypoints" not in answer["final_descent"]:
            raise ValueError(
                "no supported transfer: "
                + str(answer.get("hold", answer.get("final_descent")))
            )
        if getattr(task, "req", {}).get("grasp_test") is True and not cmd.get("preview"):
            answer = reserve_press(task, answer, bag)
        return answer
    if op == "placed":
        # A resumed request can repeat the acknowledgement of the same placement.
        if cmd["box"] not in task.req["obstacles"]:
            task.req["obstacles"].append(cmd["box"])
        task.update(task.req["scene"])
        return {"placed": True}
    if op == "hand_detour":
        return hand_detour(task, q, cmd, bag)
    if op == "connect":
        side = cmd["side"]
        start = np.array([task.q[n] for n in ARM[side]])
        goal = np.asarray(cmd["goal"])
        if goal.shape != (7,) or not np.isfinite(goal).all():
            raise ValueError("invalid endpoint")
        carried = bag if cmd.get("loaded") else None
        return_replan = cmd.get("return_replan") is True
        if return_replan and (task.req.get("grasp_test") is not True or carried is not None
                              or cmd.get("replan") is not True):
            raise ValueError("Return replanning requires an unloaded grasp-test connection")
        if side == "left":
            task.update(task.req["scene"], lift_buffer=0.020)
        try:
            direct = np.array([start, goal])
            observer = "attended_observer" in task.req
            if (observer or not cmd.get("replan")) and all(
                task.valid(side, p, carried) for p in dense(direct, 0.01)
            ):
                return {"strategy": "DIRECT", "path": direct.tolist()}
            if observer:
                # Verify the actual start separately from a candidate command
                # trim. Only the remaining candidate may be skipped.
                if not task.valid_state(side, start, carried):
                    raise ValueError("observer start collision: " + task.failure)
                if cmd.get("replan") and task.valid(side, goal, carried):
                    # Nearby wrist/shoulder alternatives stay within the
                    # survey's local angular envelope. Long returns may use
                    # the existing checked observer shoulder bypass.
                    candidate = task.observer_bypass(start, goal)
                    if candidate is not None:
                        return {"strategy": "REPLAN", "path": candidate.tolist()}
                    lo, hi = task.limits[7:14].T
                    mid = (start + goal) / 2
                    for index, offset in ((1, -0.09), (1, 0.09), (4, -0.14), (4, 0.14)):
                        via = mid.copy()
                        via[index] += offset
                        candidate = np.array([start, via, goal])
                        if (np.all(via >= lo) and np.all(via <= hi)
                                and all(task.valid(side, q, carried) for q in dense(candidate, 0.010))):
                            return {"strategy": "REPLAN", "path": candidate.tolist()}
                raise ValueError("No checked observer connection: " + task.failure)
            task.req["force_rrt"] = bool(cmd.get("replan"))
            planner_id = RETURN_PLANNER if return_replan else None
            path = planned_connection(task, side, start, goal, carried, planner_id=planner_id)
            return {"strategy": "REPLAN", "path": path.tolist()}
        finally:
            task.req.pop("force_rrt", None)
            if side == "left":
                task.update(task.req["scene"])
    raise ValueError("unknown planning operation")


def main():
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (
        "191",
        "1",
    ):
        raise RuntimeError("planning requires its local ROS graph")
    import rclpy

    folder = Path(os.environ["OPENARM_MOVEIT_MODEL_DIR"])
    rclpy.init()
    node = rclpy.create_node("active_pouch_planning")
    req = json.loads((folder / "request.json").read_text())
    try:
        task = Planning(node, req, xml=(folder / "native.urdf").read_text())
        print("ANSWER " + json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            command = json.loads(line)
            try:
                begin = task.count
                result = route(task, command)
                result["state_checks"] = task.count - begin
            except ValueError as exc:
                result = {"error": str(exc)}
            result["request_id"] = command["request_id"]
            print("ANSWER " + json.dumps(result, allow_nan=False), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
