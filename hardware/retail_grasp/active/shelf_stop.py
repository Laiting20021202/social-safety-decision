"""Attended packet-one placement with one chest RGB-D measurement and a latching hand veto."""

import json
from pathlib import Path

from active.observer_trial import FILES, TRIAL, check_fixture


def measure_shelf(folder, data):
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
    matches = check_fixture(chest[0], chest[2], cv2.imread(str(old / "initial.jpg")),
                            prior["chest"], prior["scene"])
    return chest, rigid(prior["chest"]["base_from_chest"]), dict(
        shelf_stop=TRIAL, fixed_reference_matches=matches,
        depth_stamp_ns=int(data["camera1_stamps"][2]),
    )


def check_reference(plan):
    ref = plan.get("carry_reference", {})
    if (ref.get("packet") != 1 or ref.get("knots") != 22
            or not 19 <= ref.get("kept", 0) <= 22):
        raise ValueError("搬運段偏離第一包示教路線，停止本輪")


def verify(req, plan, *, auto=False):
    if req.get('shelf_auto', False) is not auto:
        raise ValueError('Automatic release policy mismatch')
    if (req.get("shelf_stop") != TRIAL or req.get("active") is not True
            or req.get("fixed_reference_matches", 0) < 90
            or not req.get("slots") or not req.get("deck_cells")
            or not req.get("capture_sha256") or plan.get("capture_sha256") != req["capture_sha256"]
            or type(req.get("depth_stamp_ns")) is not int or req["depth_stamp_ns"] <= 0
            or abs(req["stamp_ns"] - req["depth_stamp_ns"]) > 25_000_000
            or any(k in req for k in ("lift_only", "attended_observer", "survey_rgb", "perception",
                                      "planning_only", "synthetic_fixture", "rgb_only", "wrist_rgb",
                                      "motion_authority"))):
        raise ValueError("Invalid shelf-stop RGB-D request")
    check_reference(plan["right_transfer"])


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


def confirm_release(task, plan, report):
    import numpy as np
    from active.pouch import corrected_grasp
    from route import JOINTS, LEFT_FINGER, SHELF

    p, camera, guard = task.player, task.vision, task.node.hand_guard
    epoch = p.scene_resumes
    boundary = guard.route

    def settled():
        q, speed = p.monitor()
        p.check_seat(q)
        guard.check()
        if (not task.loaded or not guard.auto_resume or guard.paused
                or (guard.present and (not camera.carrying or not guard.visible_clear(boundary)))
                or epoch != p.scene_resumes or task.registered_epoch != epoch
                or not camera.fresh_pair(synchronized=True)
                or p.grip is None or p.grip.hold is None or p.grip.lost is not None
                or not np.isfinite([q, speed]).all() or max(map(abs, speed[:-1])) > .045):
            raise RuntimeError("自動放袋條件失效，保持夾持")
        return q

    start = settled()
    # Three new, stationary chest exposures. No reuse of the carry inspection.
    offset = camera.held_pouch(p)
    q = settled()
    if offset is None or np.max(abs(np.subtract(start[:-1], q[:-1]))) > .005:
        raise RuntimeError("落點袋面無法穩定辨識，保持夾持")
    frames = task.node.model.frames(dict(zip((*JOINTS, LEFT_FINGER), [*q, camera.project.lf])))
    tip = np.linalg.solve(frames["openarm_body_link0"], frames[SHELF["tip_link"]])
    bag = tip @ corrected_grasp(camera.project.nominal, offset)
    gap = release_gap(task.auto_shelf, bag, plan["placed"])
    report("shelf_auto_release_checked", gap_mm=round(gap * 1000, 2), contact_verified=False,
           adjustment=offset, epoch=epoch)
    return q
