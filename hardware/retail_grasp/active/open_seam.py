"""Register the demonstration's open-finger stroke to the released pouch and its support."""

import numpy as np

PHASES = ("face_shelf", "lower_open_fingers", "seat_lower_seam", "release_lower_seam", "clear_shelf")
FINGERS = ("openarm_right_left_finger", "openarm_right_right_finger")


def observed_pouch_frame(row, fallback, now, phase="placed"):
    if (row and row.get("object_id") == "stocked_pouch_1" and row.get("phase") == phase
            and row.get("eyes") and 0 <= now-row.get("stamp_ns", 0) <= 2_000_000_000):
        frame = np.asarray(row.get("base_from_pouch"), float)
        if (frame.shape == (4, 4) and np.isfinite(frame).all()
                and np.allclose(frame[3], [0, 0, 0, 1])
                and np.allclose(frame[:3, :3].T @ frame[:3, :3], np.eye(3), atol=1e-4)
                and np.linalg.det(frame[:3, :3]) > .999):
            return frame, "+".join(row["eyes"]) + "+thor"
    return np.asarray(fallback), "registered_release"


def contact_object(task, frame, *, fingers=True):
    """Permit the two open finger links to contact this one pouch during seating."""
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from planner import box
    from relative_boxes import HELD_SIZE

    name = "released_seating_pouch"
    req = ApplyPlanningScene.Request()
    req.scene.is_diff = req.scene.robot_state.is_diff = True
    obj = (CollisionObject(id=name, operation=CollisionObject.REMOVE) if frame is None
           else box(name, frame[:3, 3], HELD_SIZE, rotation=frame[:3, :3]))
    req.scene.world.collision_objects = [obj]
    req.scene.allowed_collision_matrix = task.contact_matrix([(finger, name) for finger in FINGERS], fingers and frame is not None)
    if not task.call(ApplyPlanningScene, req).success:
        raise RuntimeError("cannot update released seating pouch")


def update_contact(task, phase, tip, observed=None):
    """Advance only the manipulated pouch in the planner as the open pads seat it."""
    from scipy.spatial.transform import Rotation
    state = getattr(task, "seam_contact", None)
    if state is None:
        return
    initial, aligned, first, last = state["geometry"]
    if phase == "seat_lower_seam":
        advance = np.clip((tip[0, 3]-first)/(last-first), 0., 1.)
        state["advance"] = max(state["advance"], float(advance))
    # Use the latest independent placed-pouch fix to anchor the remaining
    # motion. A return stroke never reverses material that was already seated.
    if observed is not None:
        state["anchor"] = observed, state["advance"]
        state["bin"] = None
    bucket = min(12, int(12*state["advance"]))
    fingers = phase in ("seat_lower_seam", "release_lower_seam")
    if phase == "stationary":
        fingers = state.get("fingers", False)
    if (bucket, fingers) == (state["bin"], state.get("fingers")):
        return
    origin, at = state.get("anchor", (initial, 0.))
    amount = np.clip((max(at, bucket/12)-at)/max(1.-at, 1e-6), 0., 1.)
    rotation = Rotation.from_matrix(origin[:3, :3].T @ aligned[:3, :3]).as_rotvec()
    frame = np.eye(4)
    frame[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(amount*rotation).as_matrix()
    frame[:3, 3] = origin[:3, 3] + amount*(aligned[:3, 3]-origin[:3, 3])
    contact_object(task, frame, fingers=fingers)
    state["bin"], state["fingers"] = bucket, fingers


def facing_ik(task, seed, goal):
    """Use a reachable open-pad pitch while keeping the demonstrated contact position."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from planner import TIP

    lo, hi = task.limits[:7].T
    for rise in (0., .006, .012, .018, .024):
        target = goal[:3, 3] + [0., 0., rise]

        def residual(q):
            actual = task.fk("right", q, TIP)
            angle = Rotation.from_matrix(actual[:3, :3].T @ goal[:3, :3]).as_rotvec()
            return np.r_[actual[:3, 3]-target, .012*angle, .0003*(q-seed)]

        solution = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=100)
        error = residual(solution.x)
        if np.linalg.norm(error[:3]) <= .002 and np.linalg.norm(error[3:6]) <= .012*np.deg2rad(24):
            return solution.x
    raise ValueError("registered open-finger position outside the lower-seam contact range")


def plan_open_seam(task, measured, frame, *, preview=False):
    from active.pouch import HALF_THICKNESS, reference_bounds
    from active.worker import planned_connection
    from planner import TIP, dense
    from relative_boxes import HELD_SIZE
    from route import FINGER
    from taught import load_route

    frame = np.asarray(frame, float)
    demo = load_route()
    steps = {s["name"]: s for s in demo["packets"][0]["segments"]}
    fixture, scene = demo["fixture"], task.req["scene"]
    first = task.fk("right", steps["seat_lower_seam"]["q"][0], TIP)
    # The existing rear pouch is the support face for the new row.
    row_y = scene["occupied_center_m"][1]
    on_face = frame[1, 3] - .025 * frame[1, 0]
    y = row_y + np.clip(on_face-row_y, -.012, .012)
    support_x = reference_bounds(scene)[0, 0]
    delta = np.array([support_x - fixture["board_x_m"],
                      y - first[1, 3], scene["deck_z_m"] - fixture["deck_z_m"]])
    width = float(steps["seat_lower_seam"]["finger_m"])
    # With a yawed pouch one lower corner protrudes towards the robot. Descend
    # in front of both open pads. Keep the demonstrated end depth at the shelf.
    normal = frame[:3, 0]
    low_x = first[0, 3] + delta[0]
    end_x = task.fk("right", steps["seat_lower_seam"]["q"][-1], TIP)[0, 3] + delta[0]
    contact_offset = .018
    min_face_x = frame[0, 3] - abs(frame[0, :3]) @ (HELD_SIZE/2)
    clear_x = min(low_x, min_face_x-.009)
    setback = low_x-clear_x
    touch_x = low_x
    if normal[0] > .35:
        face = frame[:3, 3] - HALF_THICKNESS*normal
        widths = np.array([y-width, y+width])
        front = face[0] - (normal[1]*(widths-face[1])+normal[2]*(first[2, 3]+delta[2]-face[2]))/normal[0]
        touch_x = float(np.clip(front.min()-.014, low_x-.065, end_x-.025))
        setback = max(setback, low_x-(front.min()-.019))
    aligned = np.eye(4)
    aligned[:3, 3] = [support_x-HALF_THICKNESS-.004, frame[1, 3], scene["deck_z_m"]+.100]
    task.seam_contact = dict(geometry=(frame, aligned, touch_x, end_x), advance=0., bin=None)
    update_contact(task, "face_shelf", first)
    task.q[FINGER] = width
    current = np.array(measured[7:14])
    paths = {}
    retreat_x = float(np.clip(low_x-setback+.04, .205, .229))
    for phase in PHASES:
        original = steps[phase]["q"]
        path = [current]
        # The preceding release and withdrawal have already run at their registered
        # poses. Join the demonstrated facing pose above the shelf from measured joints.
        if phase == "seat_lower_seam":
            # Take up lateral offset while the pads are still in front of the
            # package. Most inward travel then pushes across its face.
            start_push = task.fk("right", current, TIP)
            start_push[1, 3] = y-contact_offset
            path.append(facing_ik(task, current, start_push))
        candidates = original[-1:] if phase == "face_shelf" else original[1:]
        if phase == "release_lower_seam":
            candidates = []
            path = [np.asarray(point) for point in reversed(paths["seat_lower_seam"][2:])]
            outboard = task.fk("right", path[-1], TIP)
            outboard[:3, 3] = [retreat_x, y-.076, scene["deck_z_m"]+.072]
            path.append(facing_ik(task, path[-1], outboard))
        for raw in candidates:
            goal = task.fk("right", raw, TIP)
            goal[:3, 3] += delta
            approach = np.clip((end_x-goal[0, 3])/(end_x-low_x), 0., 1.)
            goal[0, 3] -= setback*approach
            if phase == "seat_lower_seam":
                goal[1, 3] -= contact_offset*min(1., approach/.40)
            else:
                goal[1, 3] -= .076*approach
            # Preserve a low contact across the approach while leaving
            # elbow/column clearance as the native wrist turns outboard.
            low_guard = task.req["scene"]["deck_z_m"] + .062
            goal[2, 3] = max(goal[2, 3], low_guard)
            if phase == "clear_shelf":
                goal[0, 3] = max(goal[0, 3], retreat_x)
            candidate = facing_ik(task, np.array(raw) if phase == "face_shelf" else path[-1], goal)
            if phase == "face_shelf":
                # Turn the empty wrist in the demonstrated outboard corridor,
                # then translate the facing pads to the observed row. A direct
                # joint blend swings the fingers back through the pedestal.
                turn = []
                for raw_turn in original:
                    outside = task.fk("right", raw_turn, TIP)
                    outside[1, 3] -= .034
                    turn.append(facing_ik(task, np.array(raw_turn), outside))
                entry = planned_connection(task, "right", current, turn[0])
                path = [*entry, *turn[1:]]
                high = task.fk("right", turn[-1], TIP)
                withdrawn = high.copy()
                withdrawn[0, 3] = min(high[0, 3], clear_x)
                path.append(facing_ik(task, path[-1], withdrawn))
                for fraction in (.5, 1.):
                    waypoint = withdrawn.copy()
                    waypoint[:3, 3] += fraction*(goal[:3, 3]-withdrawn[:3, 3])
                    path.append(facing_ik(task, path[-1], waypoint))
            else:
                path.append(candidate)
        if phase == "clear_shelf":
            # Reverse the verified outboard turn only after rising above
            # the package. Both fingers stay open until the shelf is clear.
            face = paths["face_shelf"]
            path.extend(np.asarray(q) for q in reversed(face))
        for point in dense(path, .012):
            update_contact(task, phase, task.fk("right", point, TIP))
            if not task.valid("right", point, finger=width):
                raise ValueError(f"{phase} at {np.round(task.fk('right', point, TIP)[:3, 3],3)} collision: {task.failure} depth {task.contact_depth_mm} mm")
        paths[phase] = np.asarray(path).tolist()
        current = path[-1]
    if preview:
        contact_object(task, None)
        task.seam_contact = None
    else:
        task.seam_contact.update(advance=0., bin=None, fingers=False)
        update_contact(task, "face_shelf", first)
    push = paths["seat_lower_seam"]
    a, b = (task.fk("right", v, TIP)[:3, 3] for v in (push[0], push[-1]))
    return dict(paths=paths, width_m=width, geometry=dict(
        start_m=a.tolist(), end_m=b.tolist(), travel_mm=np.round(1000*(b-a), 2).tolist(),
        row_y_m=float(y), contact_y_m=float(y-contact_offset), deck_z_m=scene["deck_z_m"],
        support_x_m=float(support_x), front_setback_m=setback))


def finish_seam(task, q, frame, rest):
    from active.worker import check_return
    from relative_boxes import HELD_SIZE

    frame = np.asarray(frame, float)
    center = frame[:3, 3]
    half = np.abs(frame[:3, :3]) @ (HELD_SIZE/2)
    placed = [(center-half).tolist(), (center+half).tolist()]
    # Keep the actual oriented package for the entire return. Its corner
    # outside the fabric can overlap the free corridor in a world-axis box.
    contact_object(task, frame, fingers=False)
    task.seam_contact = None
    return dict(placed=placed, return_paths=check_return(task, q[7:14], rest, None))
