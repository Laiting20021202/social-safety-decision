"""Generate joint references from a learned checkpoint and localized source/slot poses."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from policy import smooth
from release_calibration import film_features, release_bias


@dataclass
class Target:
    centre: np.ndarray
    rotation: np.ndarray
    jaw_roll_deg: float = 0.0
    face_grip: bool = False


# Printed packet coordinates: thickness X, width Y, length Z.
SIDE = Rotation.from_euler("x", -90, degrees=True).as_matrix()
# In the demonstration, the jaws close across the two film faces. Bias the
# approach in the plane of the film so the robot can also set the bag upright.
JAW_AXIS = np.array([np.sqrt(1.0 - 0.47**2 - 0.25**2), -0.47, 0.25])
TOOL_X = np.array([0.0, 0.0, 1.0]) - JAW_AXIS * JAW_AXIS[2]
TOOL_X /= np.linalg.norm(TOOL_X)
TOOL_IN_PACKET = (
    np.column_stack([TOOL_X, JAW_AXIS, np.cross(TOOL_X, JAW_AXIS)])
    @ Rotation.from_euler("y", -32.0, degrees=True).as_matrix()
)
# Keep a small component along the film for the V10 wrist, while making
# the opposing pads meet the filled faces closer to their normal.
FACE_AXIS = np.array([np.sqrt(1.-.37**2-.22**2),-.37,.22])
FACE_X = np.array([0.,0.,1.]) - FACE_AXIS*FACE_AXIS[2]
FACE_X /= np.linalg.norm(FACE_X)
FACE_TOOL = np.column_stack([FACE_X, FACE_AXIS, np.cross(FACE_X,FACE_AXIS)]) @ Rotation.from_euler("y",-32.,degrees=True).as_matrix()
CENTERED_GRIP = np.array([0.,-.006,-.020])
# Coordinates in the upright printed film. The filled lower third is accessible
# while the long edge rests on the white table. Keep the transfer waypoint separate.
LOWER_GRIP = np.array([0.0, -0.018, -0.026])
TRANSFER_OFFSET = np.array([0.0, -0.032, 0.061])
# TCP lateral offsets at seating, in metres from the shared row. The rear finger
# clears a rigid board for packet one and a compliant packet for the next two.
# These offsets were selected on free-body development trials at the lower grasp.
SEAT_LATERAL_OFFSET = (0.009, 0.002, 0.000)
SIZE = np.array([0.014, 0.118, 0.168])
SOURCE_Z = 0.041
OPEN = 0.0225
CLOSED = 0.0025


def targets(fixture, offsets):
    centre = np.array(fixture["pickup_center_m"])
    targets_src, targets_dst = [], []
    board = fixture["board_x_m"]
    deck = fixture["deck_z_m"]
    row_y = float(fixture.get("row_y_m", -0.135))
    for i in range(3):
        xy = centre[:2] + [0.0, -LOWER_GRIP[2] + offsets[i, 1]]
        src_rot = (
            Rotation.from_euler("z", offsets[i, 2]).as_matrix()
            @ Rotation.from_euler(
                "y", 6.0 + 500.0 * offsets[i, 0], degrees=True
            ).as_matrix()
            @ SIDE
        )
        targets_src.append(Target(np.r_[xy, SOURCE_Z + SIZE[1] / 2], src_rot))
        lean = np.deg2rad(18.0)
        orient = Rotation.from_euler("y", lean).as_matrix()
        # Keep room for the rear jaw. After opening the seal can settle onto
        # the board (or the previous bag). All three have the same lateral datum.
        x = board - 0.085 - 0.024 * i
        targets_dst.append(
            Target(np.array([x, row_y, deck + 0.084 * np.cos(lean)]), orient)
        )
    return targets_src, targets_dst


def observed_slot(nominal, previous_centers, *, visual=False):
    # Register both the held placement and the later open-finger stroke together.
    # A rigid backing and each compliant supporting packet produce different slip.
    center = nominal.centre.copy()
    if len(previous_centers):
        lateral_error = np.mean(np.asarray(previous_centers)[:, 1]) - nominal.centre[1]
        center[1] += np.clip(lateral_error, -.003, .003)
    if visual and len(previous_centers) >= 2:
        # The two front slots have a soft rear support. Use the last filmed
        # landing to counter its lateral release drift within the surveyed row.
        last_error = previous_centers[-1][1] - nominal.centre[1]
        center[1] -= np.clip(.85 * last_error, -.010, .010)
    center[1] -= (0.010, 0.007, 0.006)[len(previous_centers)]
    return Target(center, nominal.rotation)


def grip_pose(target, lift=0.0, offset=LOWER_GRIP):
    centre = target.centre + target.rotation @ offset + np.array([0.0, 0.0, lift])
    roll = Rotation.from_euler("y", target.jaw_roll_deg, degrees=True).as_matrix()
    return centre, target.rotation @ (FACE_TOOL if target.face_grip else TOOL_IN_PACKET) @ roll


def solve(arm, target, lift, seed, offset=LOWER_GRIP):
    p, R = grip_pose(target, lift, offset)
    guesses = [
        seed,
        np.array([0.22, 0.42, -1.24, 0.88, 0.1, 0.12, -0.4]),
        np.array([0.5, 0.55, -0.8, 1.2, 0.4, 0.45, 0.6]),
    ]
    best = None
    for g in guesses:
        q = arm.ik(p, R, g)
        pose = arm.fk(q)
        pos = np.linalg.norm(pose[:3, 3] - p)
        ang = Rotation.from_matrix(pose[:3, :3] @ R.T).magnitude()
        score = pos + 0.1 * ang + 0.0001 * np.linalg.norm(q - seed)
        if best is None or score < best[0]:
            best = (score, q, pos, ang)
        if pos < 0.001 and ang < 0.012:
            break
    if best[2] > 0.006 or best[3] > 0.065:
        raise ValueError(
            f"Pose outside calibrated reach: position {best[2]:.4f} m, rotation {best[3]:.3f} rad at {p}"
        )
    return best[1]


def cartesian_line(arm, target, begin, end, seed, n=10, offset=LOWER_GRIP):
    path = [seed]
    for z in np.linspace(begin, end, n)[1:]:
        path.append(solve(arm, target, z, path[-1],offset))
    return np.array(path)


def carry_above_deck(policy, arm, start, end):
    reference = policy.motion(arm, "carry", start, end, 31)
    A, B = arm.fk(start), arm.fk(end)
    rotations = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
    path = [start]
    for u, prior in zip(np.linspace(0, 1, len(reference))[1:-1], reference[1:-1]):
        chord = (1 - u) * A[:3, 3] + u * B[:3, 3]
        pos = chord + 0.45 * (arm.fk(prior)[:3, 3] - chord)
        arc = np.sin(np.pi * u)
        pos += np.array([0.018, -0.055, 0.10]) * arc
        path.append(arm.ik(pos, rotations(u).as_matrix(), path[-1]))
    return np.array([*path, end])


def cartesian(arm, q, positions, rotation):
    path = [q]
    for p in positions:
        path.append(arm.ik(p, rotation, path[-1]))
    return np.asarray(path)


def observed_seat(arm, q, surface, slot, index, release_model, supported=False, *, pose_name="hover", measured_joints=None):
    """Seat a measured held film against the observed backplate or preceding film plane."""
    shell, centroid, film, support_n, support_d, deck, board = surface(pose_name)
    if measured_joints is not None:
        q = measured_joints()
    tip = arm.fk(q)
    local = (shell - centroid) @ film
    held_R = tip[:3, :3].T @ film
    offset = tip[:3, :3].T @ (centroid - tip[:3, 3])
    held_yaw = np.rad2deg(np.arctan2(film[1, 0], film[0, 0]))
    # Reserve room for the rear jaw. After release the two free fingers square the facing.
    yaw = np.clip(held_yaw, -27.0, -23.0) if supported else np.clip(held_yaw, -35.0, -31.0)
    facing = (
        Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        @ Rotation.from_euler("y", 29.0 if supported else 21.0, degrees=True).as_matrix()
    )
    rel = local @ facing.T
    features = film_features(index, tip[:3, 3], centroid, film, support_n)
    drift = release_bias(release_model, features)
    yz = np.array(
        [0.0, slot.centre[1] + SEAT_LATERAL_OFFSET[index] - drift, deck + 0.0015 - rel[:, 2].min()]
    )
    yz[0] = (support_d + 0.001 - (rel @ support_n).max() - yz @ support_n) / support_n[
        0
    ]
    R = facing @ held_R.T
    xyz = yz - R @ offset
    # Measured bounds of the site hand collision mesh, relative to the fingertip centre.
    hand_front = (
        xyz[0]
        + 0.029 * abs(R[0, 0])
        + 0.084 * abs(R[0, 1])
        + max(-0.085 * R[0, 2], -0.069 * R[0, 2])
    )
    xyz[0] -= max(0.0, hand_front - (board - 0.006))
    high = xyz + [0.0, 0.0, 0.080]
    # Rotate in free space, then approach the measured lower seam vertically.
    top = arm.ik(high, R, q)
    seat = cartesian(arm, top, np.linspace(high, xyz, 14)[1:], R)
    return np.array([q, top]), seat


def brace_before_open(arm, q, surface, target_y):
    """Fit the measured held outline to the deck and backing before unloading the jaws."""
    shell, center, film, normal, plane, deck, board = surface("before_bracing")
    mount = arm.fk(q)
    local = (shell - mount[:3, 3]) @ mount[:3, :3]
    held = mount[:3, :3].T @ film
    front = normal / np.linalg.norm(normal)
    home_y = float(np.clip(target_y, center[1]-.010, center[1]+.010))
    def residual(joints):
        T = arm.fk(joints)
        points = local @ T[:3,:3].T + T[:3,3]
        R = T[:3,:3] @ held
        axis = R[:,2]
        # Leave the seam on the deck and give the back plane a small load.
        # A modest lean supplies a restoring gravity moment once the fingers leave.
        return np.r_[2.*(np.quantile(points @ front,.965)-plane-.001),
                     2.*(np.min(points[:,2])-deck-.0006),
                     1.6*(np.mean(points[:,1])-home_y),
                     .045*(axis[0]-.30), .045*axis[1], .025*R[1,0],
                     .0018*(joints-q)]
    fit = least_squares(residual, np.clip(q,arm.lower,arm.upper), bounds=(arm.lower,arm.upper),
                        max_nfev=90)
    return np.linspace(q,fit.x,16)


def phases(policy, arm, current_q, source, destination, index, surface, release_model, *, measured_carry=False, centered=False, seam_retreat=False, supported=False, indexed=False, measured_joints=None, registered_row_y=None):
    # The simulated first release slides toward the robot's negative Y side. A
    # rigid backing and a preceding compliant pouch impose different jaw clearance.
    row_center = destination.centre.copy()
    if indexed and index == 0 and measured_joints is None:
        destination = Target(destination.centre + [0.,.035,0.], destination.rotation)
    errors = []
    for roll in [0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0]:
        jaw = Target(source.centre, source.rotation, roll, centered)
        offset = CENTERED_GRIP if centered else LOWER_GRIP
        try:
            qa = solve(arm, jaw, 0.0, policy.learned("carry", 0.0)[0, :7],offset)
            rise = cartesian_line(arm, jaw, 0.0, 0.12, qa,offset=offset)
            break
        except ValueError as exc:
            errors.append(str(exc))
    else:
        raise ValueError(
            "Cannot reach the filled lower grasp along its closing axis. " + errors[0]
        )
    if index == 0:
        rest = arm.fk(current_q)
        lifted = arm.ik(rest[:3, 3] + [0, 0, 0.15], rest[:3, :3], current_q + 0.08)
        enter = np.array([current_q, lifted, rise[-1]])
    else:
        enter = policy.motion(arm, "return", current_q, rise[-1])
        if measured_joints is not None:
            from empty_return import protect
            enter = protect(arm, enter, .012)
    yield "approach", enter, OPEN, 2.5
    yield "descend", rise[::-1], OPEN, 1.2
    yield "close", qa[None, :], CLOSED, 0.75
    yield "lift", rise, CLOSED, 1.8
    high = solve(arm, destination, 0.09, policy.learned("carry", 1.0)[0, :7], TRANSFER_OFFSET)
    if measured_carry:
        # Set the final wrist orientation while the pouch is clear of both supports.
        # The rigid transform comes from the held film after lift, so a change in
        # pinch height/pad seating changes this waypoint before the shelf approach.
        _, _, film, _, _, _, _ = surface("after_lift")
        lift_tip = arm.fk(rise[-1])
        held_R = lift_tip[:3,:3].T @ film
        facing = Rotation.from_euler("z", -33, degrees=True).as_matrix() @ Rotation.from_euler("y", 21, degrees=True).as_matrix()
        desired_R = facing @ held_R.T
        high_tip = arm.fk(high)
        turn = Rotation.from_matrix(desired_R @ high_tip[:3,:3].T).magnitude()
        weight = min(1., np.deg2rad(7.) / max(turn, 1e-8))
        desired_R = Slerp([0,1], Rotation.from_matrix([high_tip[:3,:3],desired_R]))(weight).as_matrix()
        trial = arm.ik(high_tip[:3,3], desired_R, high)
        settled = arm.fk(trial)
        if (np.linalg.norm(settled[:3,3]-high_tip[:3,3]) < .003 and
                Rotation.from_matrix(settled[:3,:3].T @ desired_R).magnitude() < .035):
            high = trial
    yield "carry", carry_above_deck(policy, arm, rise[-1], high), CLOSED, 4.5
    hover = high if measured_joints is None else measured_joints()
    if measured_joints is not None and supported:
        # Reserve lateral room for the rear finger to leave the weld. The
        # midair viewing waypoint and the empty-gripper row goal stay surveyed.
        destination = Target(row_center+[0.,.030,0.], destination.rotation)
    align, seat = observed_seat(arm, hover, surface, destination, index, release_model, supported, measured_joints=measured_joints)
    yield "align", align, CLOSED, 1.35
    if measured_joints is not None:
        # Re-measure after the wrist turn. A slip during alignment changes
        # the final TCP position as well as its orientation.
        hover = measured_joints()
        _, updated = observed_seat(arm, hover, surface, destination, index, release_model, supported,
                                   pose_name="aligned_hover", measured_joints=measured_joints)
        seat = np.vstack([measured_joints(), updated])
    yield "seat", seat, CLOSED, 2.0
    # Use fresh seam height after loading the compliant pack.
    shell, centroid, film, n, d, deck, board = surface("after_seating")
    qb = seat[-1]
    tip = arm.fk(qb)
    delta_z = np.clip(deck + 0.0006 - shell[:, 2].min(), -0.016, 0.005)
    press = cartesian(
        arm,
        qb,
        [
            tip[:3, 3] + [0.002 * u, 0.0, delta_z * u]
            for u in np.linspace(0.0, 1.0, 8)[1:]
        ],
        tip[:3, :3],
    )
    yield "press", press, CLOSED, 0.85
    qb = press[-1]
    if supported and (not indexed or index == 0):
        for _ in range(2):
            braced = brace_before_open(arm, qb, surface, destination.centre[1])
            yield "brace_before_open", braced, CLOSED, 1.4
            qb = braced[-1]
    if measured_joints is not None:
        # Verify the bottom weld against the surveyed deck before opening.
        # Adjust the height from a fresh picture, without sliding a loaded
        # seam sideways. Large or unobservable errors keep the grip closed.
        for attempt in range(3):
            shape, _, attitude, support_normal, support_front, deck, board = surface("verify_bottom")
            gap = float(shape[:,2].min()-deck)
            if abs(gap)<=.0055 and attitude[2,2]>.65:
                break
            if attempt==2 or not -.012 < gap < .023 or attitude[2,2]<=.65:
                raise ValueError(f"Visual seating unconfirmed: bottom {gap*1000:.1f} mm from deck")
            qb = measured_joints()
            pose = arm.fk(qb)
            shift = [0.,0.,np.clip(.0006-gap,-.009,.006)]
            path = cartesian(arm,qb,np.linspace(pose[:3,3],pose[:3,3]+shift,7)[1:],pose[:3,:3])
            yield "correct_bottom", path, CLOSED, .55
            qb = path[-1]
    tip = arm.fk(qb)
    opening = .034 if seam_retreat else .028
    if supported and (not indexed or index == 0):
        opening = .035 if indexed else .040
    if measured_joints is not None and index:
        from visual_release import release_width
        measured_tip = arm.fk(measured_joints())
        opening = release_width(measured_tip, np.array([1.,0.,0.]), board, maximum=opening, clearance=.003)
        opening = release_width(measured_tip, support_normal, support_front, maximum=opening, compliant_previous=True)
    yield "open", qb[None, :], opening, 1.4
    out = -0.115 * tip[:3, 2]
    exit_points = [tip[:3, 3] + u * out for u in np.linspace(0, 1, 14)[1:]]
    if seam_retreat:
        # An oblique pull can sweep the loose welded flange sideways. Leave
        # along the measured film first, then rejoin the open-hand route.
        _, _, released_film, _, _, _, _ = surface("after_opening")
        normal = released_film[:,0]
        upward = np.array([0.,0.,1.])
        tangent = upward - normal*np.dot(normal,upward)
        if np.linalg.norm(tangent) < .65:
            raise ValueError("Released film tipped before withdrawal")
        clear = .055*tangent/np.linalg.norm(tangent)
        exit_points = [tip[:3,3]+u*clear for u in np.linspace(0,1,9)[1:]]
        exit_points += [tip[:3,3]+clear+u*(out-clear) for u in np.linspace(0,1,11)[1:]]
    if supported and (not indexed or index == 0):
        # Release the palm load along the longitudinal direction of the film,
        # then return to the free-space corridor after passing its upper weld.
        clear = .125*tangent/np.linalg.norm(tangent)
        if indexed or measured_joints is not None:
            # A raised finger alongside the weld must leave the backing as it
            # rises. Advancing towards the board can scrape it with an open jaw.
            clear[0] = min(clear[0],-.006)
        exit_points = [tip[:3,3]+u*clear for u in np.linspace(0,1,20)[1:]]
        exit_points += [tip[:3,3]+clear+u*(out-clear) for u in np.linspace(0,1,15)[1:]]
    retreat = cartesian(arm, qb, exit_points, tip[:3, :3])
    yield "withdraw", retreat, opening, 2.2
    # A wide square-facing stroke seats both edges with equal depth.
    shell, centroid, film, n, d, deck, board = surface("after_withdrawal")
    facing = Rotation.from_euler("y", 43, degrees=True).as_matrix() @ np.array(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    # Use the physical row center for the open-hand facing stroke. The loaded
    # release offset would put the empty wrist too close to the trunk.
    y = row_center[1] if registered_row_y is None else registered_row_y

    def square_points(height, gap):
        z = deck + height
        support_x = (d - y * n[1] - z * n[2]) / n[0]
        goal = np.array([support_x - gap, y, z])
        far = goal - [0.09, 0.0, 0.0]
        far[0] = max(0.234, far[0])
        return far, goal

    low, low_goal = square_points(0.041, 0.043 if supported and (not indexed or index == 0) else 0.029)
    upper, upper_goal = square_points(0.112, 0.038 if supported and (not indexed or index == 0) else 0.034)
    high_tip = low + [0.0, 0.0, 0.16]
    wrist = arm.ik(high_tip, facing, retreat[-1])
    above = arm.fk(retreat[-1])[:3, 3]
    clear = arm.ik(above + [-0.045, 0.0, 0.035], tip[:3, :3], retreat[-1])
    turn = np.array([retreat[-1], clear, wrist])
    yield "face_shelf", turn, 0.040, 1.8
    down = cartesian(arm, wrist, np.linspace(high_tip, low, 14)[1:], facing)
    yield "lower_open_fingers", down, 0.040, 1.6
    base = cartesian(arm, down[-1], np.linspace(low, low_goal, 18)[1:], facing)
    yield "seat_lower_seam", base, 0.040, 2.5
    yield "release_lower_seam", base[::-1], 0.040, 1.4
    outline, center, film, _, _, _, _ = surface("after_lower_seam")
    yaw = np.rad2deg(np.arctan2(film[1, 0], film[0, 0]))
    lean = np.rad2deg(np.arctan2(film[0, 2], film[2, 2]))
    side = np.rad2deg(np.arctan2(film[1, 2], film[2, 2]))
    if lean > (28. if measured_joints is not None else 17.0 + 3.0 * index):
        # With the top already supported, advance the lower seam to reduce excessive lean.
        extra = np.clip(
            0.115 * (np.sin(np.deg2rad(lean)) - np.sin(np.deg2rad(15.0 + 3.0 * index))),
            0.004,
            0.014,
        )
        second_goal = low_goal + [extra, 0.0, 0.0]
        seat_base = cartesian(
            arm, base[0], np.linspace(low, second_goal, 18)[1:], facing
        )
        yield "straighten_lower_seam", seat_base, 0.040, 1.8
        yield "unload_lower_seam", seat_base[::-1], 0.040, 1.5
        _, center, film, _, _, _, _ = surface("after_straightening")
        yaw = np.rad2deg(np.arctan2(film[1, 0], film[0, 0]))
        lean = np.rad2deg(np.arctan2(film[0, 2], film[2, 2]))
        side = np.rad2deg(np.arctan2(film[1, 2], film[2, 2]))
    if indexed and index and 30. < lean < 60.:
        # The upper facing already rests on the preceding pouch. Correct the
        # lower edge at a lower height while keeping the stroke in front of it.
        # Re-observe after unloading. Stop pulsing if the edge does not respond.
        far, goal = square_points(.029,.018)
        reposition = cartesian(arm,base[0],np.linspace(low,far,9)[1:],facing)
        yield "lower_to_leaning_foot",reposition,.040,1.0
        origin = reposition[-1]
        for _ in range(2):
            push = cartesian(arm,origin,np.linspace(far,goal,17)[1:],facing)
            yield "seat_leaning_foot",push,.040,1.7
            yield "unload_leaning_foot",push[::-1],.040,1.25
            _, center, film, _, _, _, _ = surface("after_foot_correction")
            yaw = np.rad2deg(np.arctan2(film[1,0],film[0,0]))
            revised = np.rad2deg(np.arctan2(film[0,2],film[2,2]))
            side = np.rad2deg(np.arctan2(film[1,2],film[2,2]))
            improvement, lean = lean-revised,revised
            if lean <= 28. or improvement < 2.:
                break
        yield "clear_leaning_foot",reposition[::-1],.040,1.0
    if (
        abs(yaw) <= (4.8 if measured_joints is not None else 4.0)
        and 2.0 <= lean <= (28. if measured_joints is not None else 22.0)
        and abs(side) <= (5.5 if measured_joints is not None else 4.0)
        and abs(center[1] - y) < 0.015
    ):
        # Stop pressing once the free pouch rests square. Unneeded preload can spring it off the shelf.
        yield "clear_shelf", down[::-1], 0.040, 1.8
        yield "return_wrist", turn[::-1], 0.023, 1.8
        return
    up = cartesian(arm, base[0], np.linspace(low, upper, 14)[1:], facing)
    yield "level_with_facing", up, 0.040, 1.3
    reach = cartesian(arm, up[-1], np.linspace(upper, upper_goal, 16)[1:], facing)
    yield "square_the_facing", reach, 0.040, 2.0
    if measured_joints is not None:
        # Fingers cover the printed features during the facing stroke. Take
        # the reading after unloading; use a new approach only if correction
        # is still warranted.
        yield "unload_for_inspection", reach[::-1], .040, 1.25
    # Move the loaded front pads laterally while the rear support fixes the facing.
    _, center, measured_film, previous_n, previous_d, _, _ = surface("after_squaring")
    if measured_joints is not None:
        from visual_release import facing_press
        prior_angle = np.inf
        for _ in range(2):
            yaw_deg = abs(np.rad2deg(np.arctan2(measured_film[1,0],measured_film[0,0])))
            planned = facing_press(center,measured_film,previous_n,previous_d,deck,facing)
            if planned is None or prior_angle-yaw_deg<2.:
                break
            far,goal,gap = planned
            wrist_q = measured_joints()
            start = arm.fk(wrist_q)[:3,3]
            approach = cartesian(arm,wrist_q,np.linspace(start,far,11)[1:],facing)
            yield "view_yawed_corner", approach, gap, .9
            push = cartesian(arm,approach[-1],np.linspace(far,goal,16)[1:],facing)
            yield "square_visible_corner",push,gap,1.25
            yield "unload_visible_corner",push[::-1],gap,1.1
            yield "inspect_visible_corner",approach[::-1],.040,.9
            _,center,measured_film,previous_n,previous_d,_,_ = surface("after_corner_alignment")
            prior_angle = yaw_deg
    error = y - center[1]
    if abs(error) > (.012 if measured_joints is not None else .005):
        if measured_joints is not None:
            yield "approach_for_centering", reach, .040, 1.25
        stroke = np.clip(0.9 * error, -0.014, 0.014)
        lateral = cartesian(
            arm,
            reach[-1],
            [
                upper_goal + [0.001 * u, stroke * u, 0.0]
                for u in np.linspace(0.0, 1.0, 9)[1:]
            ],
            facing,
        )
        yield "center_facing", lateral, 0.040, 0.85
        # Retract normal to the film before returning to the central clearance corridor.
        pull = cartesian(
            arm,
            lateral[-1],
            [
                upper_goal + [0.001, stroke, 0.0] + u * (upper - upper_goal)
                for u in np.linspace(0.0, 1.0, 12)[1:]
            ],
            facing,
        )
        reach = np.vstack([reach[0], pull[::-1]])
    elif measured_joints is not None:
        reach = reach[:1]
    yield (
        "clear_shelf",
        np.vstack([reach[::-1], up[::-1][1:], down[::-1][1:]]),
        0.040,
        3.0,
    )
    yield "return_wrist", turn[::-1], 0.023, 1.8


def home_paths(policy, arm, current):
    rest = arm.fk(policy.start_q)
    lifted = arm.ik(rest[:3, 3] + [0.0, 0.0, 0.15], rest[:3, :3], policy.start_q + 0.08)
    return [np.array([current, lifted]), np.array([lifted, policy.start_q])]


def reference(path):
    """C¹ shape-preserving interpolation and zero endpoint velocity and acceleration."""
    if len(path) == 1:
        return lambda u: path[0].copy()
    interp = PchipInterpolator(np.linspace(0.0, 1.0, len(path)), path, axis=0)
    return lambda u: interp(smooth(u))
