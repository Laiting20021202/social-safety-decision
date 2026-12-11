"""Attended packet-one placement with one chest RGB-D measurement and a latching hand veto."""

import json
import os
from pathlib import Path

from active.observer_trial import FILES, TRIAL, fixture_pairs, zone_count


def shared_shift(pairs, camera):
    """A shelf-only displacement must never trigger camera realignment."""
    import numpy as np

    a, b, background, shelf = pairs
    if background.sum() < 60 or shelf.sum() < 30:
        return False
    shift = np.median((b - a)[background], axis=0)
    rim = np.median((b - a)[shelf], axis=0)
    if not (5 < np.linalg.norm(shift) <= 7 and np.linalg.norm(shift - rim) <= 2):
        return False
    # The median is only a consistency test, never a calibration or a pose.
    zone_count(a, b - shift, shelf, camera, shelf=True)
    return True


def background_tracks(reference, current, pairs, camera, scene):
    """Add independent, bidirectionally tracked corners only outside the fixture."""
    import cv2
    import numpy as np
    from active.observer_trial import image_hull, observer_keepout

    a, b, background, shelf = pairs
    old, new = (cv2.cvtColor(view[0], cv2.COLOR_BGR2GRAY) for view in (reference, current))
    corners = cv2.goodFeaturesToTrack(old, 1200, .01, 7)
    if corners is None:
        raise ValueError("胸鏡背景缺少可追蹤角點")
    hull = image_hull(observer_keepout(scene), current[2], np.linalg.inv(camera["base_from_chest"]))

    def outside(uv):
        return np.array([cv2.pointPolygonTest(hull, tuple(p), True) < -12 for p in uv])

    u = corners.reshape(-1, 2)
    u = u[outside(u) & (np.linalg.norm(u[:, None] - a, axis=2).min(axis=1) > 6)]
    if not len(u):
        raise ValueError("胸鏡缺少獨立背景角點")
    v, forward, _ = cv2.calcOpticalFlowPyrLK(old, new, u, None, winSize=(15, 15), maxLevel=2)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(new, old, v, None, winSize=(15, 15), maxLevel=2)
    keep = ((forward.ravel() == 1) & (reverse.ravel() == 1) & outside(v)
            & (np.linalg.norm(u - back, axis=1) < .5)
            & np.all((v >= 0) & (v <= np.array(new.shape[::-1]) - 1), axis=1))
    n = int(keep.sum())
    return (np.vstack((a, u[keep])), np.vstack((b, v[keep])),
            np.r_[background, np.ones(n, bool)], np.r_[shelf, np.zeros(n, bool)])


def chest_rotation(reference, current, pairs, chest, *, shared=False):
    """Fit the background, reserve separate geometry for independent verification."""
    import cv2
    import numpy as np
    from geometry import fit as rigid_fit, points, rigid

    a, b, background, shelf = pairs
    k = current[2]
    if not np.allclose(reference[2], k, atol=.1):
        raise ValueError("基準深度內參不符")
    old, new = points(reference, a), points(current, b)
    z = np.c_[old[:, 2], new[:, 2]]
    depth = np.all((z > .16) & (z < 1.2), axis=1)

    def distinct(zone):
        ids = np.flatnonzero(zone & depth)
        return ids[np.unique(np.rint(old[ids] / .006), axis=0, return_index=True)[1]]

    fit = distinct(background & (np.linalg.norm(a - b, axis=1) <= 7))
    # Reserve independent background features even when depth is dense.
    if shared:
        # Reserve one in four spatially distinct samples and their neighbourhoods.
        fit = fit[np.arange(len(fit)) % 4 != 0]
    elif len(fit) > 24:
        fit = fit[np.linspace(0, len(fit) - 1, 24, dtype=int)]
    depth_spread = np.array(chest["size"][::-1]) * .15
    if len(fit) < 18 or np.any(np.ptp(a[fit], axis=0) < depth_spread):
        raise ValueError("胸鏡背景缺少分散的深度配對，無法複核小角度偏移")

    def rays(uv):
        p = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T
        return p / np.linalg.norm(p, axis=1, keepdims=True)

    # Map current optical rays into the pinned reference camera frame.
    u, _, vt = np.linalg.svd(rays(b[fit]).T @ rays(a[fit]))
    correction = np.eye(4)
    correction[:3, :3] = vt.T @ u.T
    rotation = rigid(correction)[:3, :3]
    # Reject apparent motion of the shelf alone. A translation must also
    # improve the metric residual on the independent background and shelf.
    candidate = rigid_fit(new[fit], old[fit])
    translation = np.linalg.norm(candidate[:3, 3])
    def residual(transform, ids):
        return np.linalg.norm(new[ids] @ transform[:3, :3].T + transform[:3, 3] - old[ids], axis=1)

    translated = False
    if .001 <= translation <= .006 and np.linalg.norm(cv2.Rodrigues(candidate[:3, :3])[0]) <= np.deg2rad(1):
        if np.median(residual(candidate, fit)) + .0005 < np.median(residual(correction, fit)):
            correction = rigid(candidate)
            rotation = correction[:3, :3]
            translated = True
    angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(rotation)[0])))
    projected = rays(b) @ rotation.T @ k.T
    if translated:
        projected[depth] = (new[depth] @ rotation.T + correction[:3, 3]) @ k.T
    aligned = projected[:, :2] / projected[:, 2:]
    # No fitting pixels count toward the background gate. Shelf matches
    # never participate in the estimate, including during shared shifts.
    separation = np.linalg.norm(a[:, None] - a[fit], axis=2).min(axis=1)
    held = background & (separation > 6)
    count = zone_count(a, aligned, held, chest)
    count += zone_count(a, aligned, shelf, chest, shelf=True)
    evidence = dict(translation_mm=round(float(np.linalg.norm(correction[:3, 3])) * 1000, 3),
                    angle_deg=round(angle, 4), fit_points=len(fit),
                    reference_from_current=correction.tolist())
    for key, check in (("background", held), ("shelf", shelf)):
        ids = distinct(check)
        name = "胸鏡背景" if key == "background" else "固定貨架"
        if len(ids) < 18 or np.any(np.ptp(a[ids], axis=0) < depth_spread):
            raise ValueError(f"{name}獨立深度配對不足，無法複核與底座的相對位置")
        if translated:
            ray_error = np.linalg.norm(new[ids] @ (vt.T @ u.T).T - old[ids], axis=1)
            if np.median(residual(correction, ids)) >= np.median(ray_error):
                raise ValueError(f"{name}獨立檢查不支持相機位置修正")
        pixel_error = np.linalg.norm(aligned[check] - a[check], axis=1)
        px = np.percentile(pixel_error, 80)
        mm = 1000 * np.percentile(residual(correction, ids), 80)
        if not (px <= 2 and mm <= 4):
            raise ValueError(f"{name}相對位置複核不符，P80 {px:.2f} px、{mm:.2f} mm，請保持停用")
        evidence[key] = dict(p80_px=round(float(px), 3), p80_mm=round(float(mm), 3),
                             depth_points=len(ids))
        if shared:
            evidence[key]["inliers"] = int((pixel_error <= 5).sum())
            evidence[key]["points"] = int(check.sum())
    return correction, count, evidence


def fixture_gate(pairs, camera, *, auto):
    """Return raw matches, or request a depth check for a camera shift."""
    a, b, background, shelf = pairs
    try:
        rim = zone_count(a, b, shelf, camera, shelf=True)
    except ValueError:
        if not auto or not shared_shift(pairs, camera):
            raise
        rim = None
    try:
        bg = zone_count(a, b, background, camera)
    except ValueError:
        if not auto:
            raise
        return None, rim is None
    if rim is None:
        raise ValueError("背景穩定但貨架位置不符，請保持停用")
    return bg + rim, False


def measure_shelf(folder, data, *, auto=False):
    import cv2
    import station
    from geometry import decode, rigid

    # Reuse only the fixed chest survey. Shelf height, support and occupied
    # volume must all come from the current aligned exposure.
    old = Path.home() / ".local/state/openarm-cod-grasp" / TRIAL / "active-data"
    for name, digest in FILES.items():
        if station.digest(old / name) != digest:
            raise ValueError("Changed fixed reference " + name)
    if station.digest(folder / "native.urdf") != FILES["native.urdf"]:
        raise ValueError("Changed V10 robot description")
    prior = json.loads((old / "request.json").read_text())
    chest = decode(data, "camera1", paired=False)
    camera = prior["chest"]
    base = rigid(camera["base_from_chest"])
    pairs = fixture_pairs(chest[0], chest[2], cv2.imread(str(old / "initial.jpg")),
                          camera, prior["scene"])
    matches, shared = fixture_gate(pairs, camera, auto=auto)
    extra = {}
    if matches is None:
        import numpy as np

        archive = old / "data.npz"
        if station.digest(archive) != prior["capture_sha256"]:
            raise ValueError("基準深度指紋不符，請保持停用")
        with np.load(archive, allow_pickle=False) as source:
            reference = decode(source, "camera1", paired=False)
        pairs = background_tracks(reference, chest, pairs, camera, prior["scene"])
        correction, matches, evidence = chest_rotation(reference, chest, pairs, camera, shared=shared)
        if shared:
            evidence["shared_shift"] = True
        base = rigid(base @ correction)
        extra["chest_rotation_check"] = evidence
        print(f"本輪相對位置複核 {matches} 點通過，胸鏡修正 {evidence['angle_deg']}°、{evidence.get('translation_mm', 0)} mm，重新量架及驗路。", flush=True)
    return chest, base, dict(
        **extra,
        shelf_stop=TRIAL, fixed_reference_matches=matches,
        depth_stamp_ns=int(data["camera1_stamps"][2]),
    )


X9_REFERENCE = os.environ.get("OPENARM_X9_REFERENCE")
if X9_REFERENCE and (os.environ.get("OPENARM_GRASP_IO"), os.environ.get("ROS_DOMAIN_ID"),
                     os.environ.get("ROS_LOCALHOST_ONLY")) != ("isaac", "198", "1"):
    raise RuntimeError("The X9 survey is restricted to local Isaac I/O")
GRASP_FIXTURE = "x9-b3-037" if X9_REFERENCE else "20261209-143523-esqITx3a"


def grasp_fixture(rgb, k):
    """Reuse the verified camera pose and workcell of the fixed taught route."""
    import cv2
    import station
    from active.observer_trial import check_fixture

    old = Path.home() / ".local/state/openarm-cod-grasp" / GRASP_FIXTURE / "active-data"
    hashes = {
        "request.json": "7ea3733571415321c1ca161687d350b7e91361c5d88577e598ee4cb300999c86",
        "initial.jpg": "746dba897f8c066874ba807d3ed816cca114bcd861f6d0c9526aaf1b31c7b01a",
    }
    if X9_REFERENCE:
        old = Path(X9_REFERENCE)
        hashes = {"request.json": os.environ["OPENARM_X9_DIGEST"]}
    for name, digest in hashes.items():
        if station.digest(old / name) != digest:
            raise ValueError("Changed grasp reference " + name)
    if X9_REFERENCE:
        survey = json.loads((old / "request.json").read_text())
        if (survey["scene"]["fixture"] != GRASP_FIXTURE or station.digest(old / "initial.jpg") != survey["initial_sha256"]
                or station.digest(old / "data.npz") != survey["capture_sha256"]):
            raise ValueError("Changed B3 reference")
    if station.digest(old / "native.urdf") != FILES["native.urdf"]:
        raise ValueError("Changed V10 robot description")
    prior = json.loads((old / "request.json").read_text())
    chest = {name: prior["chest"][name] for name in ("K", "size", "base_from_chest", "print_scale_m")}
    matches = check_fixture(rgb, k, cv2.imread(str(old / "initial.jpg")), chest, prior["scene"])
    return dict(shelf_stop=TRIAL, grasp_fixture=GRASP_FIXTURE, fixed_reference_matches=matches,
                chest=chest, scene=prior["scene"], obstacles=prior["obstacles"],
                slots=prior["slots"], deck_cells=prior["deck_cells"])


def check_reference(plan):
    ref = plan.get("carry_reference", {})
    raised = ref.get("raised_knots", [])
    if (not isinstance(raised, list) or any(type(k) is not int or not 1 <= k < 22 for k in raised)
            or len(set(raised)) != len(raised)):
        raise ValueError("Invalid raised carry reference")
    if (ref.get("packet") != 1 or ref.get("knots") != 22
            or not 19 <= ref.get("kept", 0) + len(raised) <= 22):
        raise ValueError("搬運段偏離第一包示教路線，停止本輪")


def verify(req, plan, *, auto=False, grasp=False):
    if req.get('grasp_test', False) is not grasp or (grasp and not auto):
        raise ValueError('Grasp test policy mismatch')
    if req.get('shelf_auto', False) is not auto:
        raise ValueError('Automatic release policy mismatch')
    if "chest_rotation_check" in req and not auto:
        raise ValueError("Chest rotation correction requires shelf-auto")
    if 'perception' in req and not (auto and req['perception'] == 'temporal3d'):
        raise ValueError('Unsupported shelf-stop perception mode')
    if (req.get("shelf_stop") != TRIAL or req.get("active") is not True
            or req.get("fixed_reference_matches", 0) < 90
            or (not req.get("slots") or not req.get("deck_cells"))
            or not req.get("capture_sha256") or plan.get("capture_sha256") != req["capture_sha256"]
            or (not grasp and (type(req.get("depth_stamp_ns")) is not int
                               or req["depth_stamp_ns"] <= 0
                               or abs(req["stamp_ns"] - req["depth_stamp_ns"]) > 25_000_000))
            or any(k in req for k in ("lift_only", "attended_observer", "survey_rgb",
                                      "planning_only", "synthetic_fixture", "rgb_only", "wrist_rgb",
                                      "motion_authority"))):
        raise ValueError("Invalid shelf-stop RGB-D request")
    if grasp:
        expected = ["left_view", "observe_again", "assisted_pickup", "right_transfer"]
        transfer = plan.get("right_transfer") or {}
        pickup = plan.get("assisted_pickup", {})
        view = plan.get("left_view", {})
        if ('perception' in req or not req.get('existing_driver')
                or req.get('grasp_fixture') != GRASP_FIXTURE
                or plan.get("stages") != expected
                or not transfer.get("withdraw") or not transfer.get("final_descent", {}).get("waypoints")
                or not all(transfer.get("return_paths", {}).get(side) for side in ("left", "right"))
                or view.get("hold") or not view.get("path") or view.get("hand_lift_m", 0) < .08
                or "hold" in pickup or pickup.get("checked") != ["approach", "descend", "close", "lift"]
                or not pickup.get("entry")):
            raise ValueError("Invalid grasp test plan")
    check_reference(plan.get("right_transfer") or {})


def release_gap(req, frame, planned):
    """Recompute the observed bag envelope over the measured deck, in base coordinates."""
    import numpy as np
    from planner import supported_seam

    scene = req["scene"]
    cells = {tuple(cell) for cell in req["deck_cells"]}
    if not np.isfinite(frame).all() or not supported_seam(frame, cells, scene["occupied_front_m"]):
        raise ValueError("袋底超出已量測的層板支撐區，保持夾持")
    half = abs(frame[:3, :3]) @ np.array([.020, .075, .100])
    box = np.array([frame[:3, 3] - half, frame[:3, 3] + half])
    gap = box[0, 2] - scene["deck_z_m"]
    # The placement solver targets 4 mm and enforces at least 2 mm clearance.
    # Keep the observed envelope within the checked withdrawal allowance.
    if not .002 <= gap <= .006 or not np.allclose(box, planned, atol=.006, rtol=0):
        raise ValueError("袋底高度或袋身位置與落點不符，保持夾持")
    return float(gap)


def stationary_sweep(task, measured):
    """Check both held poses and the gripper travel while the next path is built."""
    import numpy as np
    from active.sweep import RouteSweep

    lo, hi = task.node.limits[-1]
    widths = np.linspace(lo, hi, 1 + int(np.ceil((hi - lo) / .005)))
    points = [(*q[:-1], width) for q in (measured, task.player.command) for width in widths]
    camera = task.vision
    return RouteSweep(camera.project, camera.chest, points, camera.carrying)


class RecheckRelease(Exception):
    """The handoff was interrupted after confirming support and before the jaws opened."""


class PlacementUpdate(Exception):
    def __init__(self, offset, *, fresh_rgb=True, obstacle=None):
        self.offset = offset
        self.fresh_rgb = fresh_rgb
        self.obstacle = obstacle
        super().__init__("Held pouch moved relative to the jaws")


def bottom_obstruction(frame, obstacles, deck):
    """Test reported scene boxes against the seam's short path down to the deck."""
    import cv2
    import numpy as np
    from itertools import product

    if not len(obstacles):
        return None
    seam = np.array(list(product((-.020, .020), (-.075, .075), (-.100,))))
    seam = seam @ frame[:3, :3].T + frame[:3, 3]
    footprint = cv2.convexHull(seam[:, :2].astype("f4"))
    for box in obstacles:
        lo, hi = np.asarray(box)
        if hi[2] <= deck or lo[2] > seam[:, 2].max() + .002:
            continue
        corners = np.array(list(product(*zip(lo[:2], hi[:2]))), dtype="f4")
        overlap, _ = cv2.intersectConvexConvex(footprint, cv2.convexHull(corners))
        if overlap > 0:
            return np.asarray(box).tolist()
    return None


def confirm_release(task, plan, report):
    import numpy as np
    from active.pouch import corrected_grasp
    from route import JOINTS, LEFT_FINGER, SHELF

    p, camera, guard = task.player, task.vision, task.node.hand_guard
    direct = getattr(task, "grasp_test", False) is True
    epoch = p.scene_resumes
    boundary = guard.route

    def settled():
        q, speed = p.monitor()
        p.check_seat(q)
        pair = direct or camera.fresh_pair(synchronized=True)
        guard.check()
        quiet = p.arm_stationary(speed, .045) if direct else max(map(abs, speed[:-1])) <= .045
        if direct and (guard.paused or epoch != p.scene_resumes or not pair or not quiet):
            p.wait(.02)
            return None
        if (not task.loaded or not guard.auto_resume or guard.paused
                or (guard.present and (not camera.carrying or not guard.visible_clear(boundary)))
                or epoch != p.scene_resumes or (not direct and task.registered_epoch != epoch)
                or not pair
                or p.grip is None or p.grip.hold is None or p.grip.lost is not None
                or not np.isfinite([q, speed]).all() or not quiet):
            raise RuntimeError("自動放袋條件失效，保持夾持")
        return q

    while True:
        epoch = p.scene_resumes
        start = settled()
        if start is None:
            continue
        # Request a new stationary observation after every hand hold.
        offset = None if direct else camera.held_pouch(p)
        q = settled()
        if q is None or np.max(abs(np.subtract(start[:-1], q[:-1]))) > .005:
            if not direct:
                raise RuntimeError("落點袋面無法穩定辨識，保持夾持")
            report("awaiting_release_observation", phase=task.phase, epoch=p.scene_resumes)
            continue
        frames = task.node.model.frames(dict(zip((*JOINTS, LEFT_FINGER), [*q, camera.project.lf])))
        tip = np.linalg.solve(frames["openarm_body_link0"], frames[SHELF["tip_link"]])
        if offset is None and not direct:
            raise RuntimeError("落點袋面無法穩定辨識，保持夾持")
        source = plan.get("press_source", "carried_pose") if direct else "release_rgb"
        measured = (corrected_grasp(camera.project.nominal, offset, jaw_plane=direct)
                    if offset is not None else camera.project.bag)
        frame = tip @ measured
        if direct:
            live = task.node.current_shelf_boxes()
            obstacle = bottom_obstruction(frame, [*task.auto_shelf.get("obstacles", []), *live],
                                          task.auto_shelf["scene"]["deck_z_m"])
            if obstacle is not None:
                report("placement_obstruction", box=obstacle)
                raise PlacementUpdate(offset if offset is not None else task.pouch_adjustment,
                                      fresh_rgb=offset is not None, obstacle=obstacle)
        try:
            gap = release_gap(task.auto_shelf, frame, plan["placed"])
        except ValueError as exc:
            if not direct:
                raise
            previous = camera.project.bag
            if (np.linalg.norm(previous[:3, 3] - measured[:3, 3]) > .002
                    or np.linalg.norm(previous[:3, :3] - measured[:3, :3]) > .025):
                raise PlacementUpdate(offset) from exc
            # The controller reached the collision-checked seat within its native
            # pose tolerance. Verify the planned support again at that exact seat.
            seat_frame = task.node.precision_frames["seat"] @ measured
            gap = release_gap(task.auto_shelf, seat_frame, plan["placed"])
            report("release_at_checked_seat", actual_reason=str(exc))
        report("shelf_auto_release_checked", gap_mm=round(gap * 1000, 2), contact_verified=False,
               adjustment=task.pouch_adjustment if direct else offset, pose_source=source, bottom_obstruction=None, epoch=epoch)
        return q
