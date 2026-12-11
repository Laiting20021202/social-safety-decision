"""Attended empty observation over the fixed 2026-12-07 fixture. Never pick."""

import json
import secrets
import time
from pathlib import Path

TRIAL = "20261207-185415-y5tXk1mO"
FILES = {
    "request.json": "ffaf0bf0bae729387bb226c6f47292900f5d2d9d4c968adcc6eb37c9b62cf88e",
    "initial.jpg": "6356f27d94d2927f70919e332e9243c6798f34d2283bd4cc14a13795e89ca7b2",
    "native.urdf": "43bc9de9b1da08edadbd9f959b31fdddf324e54d800bdbd0b2ee57d551ca3002",
}


def observer_keepout(scene):
    _, y, _ = scene["occupied_center_m"]
    z = scene["deck_z_m"]
    return [
        [scene["occupied_front_m"] - 0.05, y - 0.18, z - 0.02],
        [scene["board_x_m"] + 0.03, y + 0.18, z + 0.30],
    ]


def image_hull(bounds, intrinsics, optical_from_base):
    import cv2
    import numpy as np
    from itertools import product

    lo, hi = np.asarray(bounds, dtype=float)
    if not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Invalid fixed observer bounds")
    corners = np.array(list(product(*zip(lo, hi))))
    local = corners @ optical_from_base[:3, :3].T + optical_from_base[:3, 3]
    if not np.isfinite(local).all() or np.any(local[:, 2] <= 0.08):
        raise ValueError("Fixed observer bounds outside chest projection")
    projected = local @ intrinsics.T
    return cv2.convexHull((projected[:, :2] / projected[:, 2:]).astype("f4"))


def fixture_pairs(rgb, k, reference, chest, scene):
    """Check fixed camera and shelf texture while excluding the pouch region."""
    import cv2
    import numpy as np
    from rgb_start import correspondences

    if (reference is None or rgb.shape != reference.shape
            or list(rgb.shape[:2]) != chest["size"] or not np.allclose(k, chest["K"], atol=0.1)):
        raise ValueError("Chest resolution or lens calibration changed")
    optical = np.linalg.inv(chest["base_from_chest"])
    zone = observer_keepout(scene)
    if scene.get("fixture") == "x9-b3-037":
        # The cans flanking the 328 mm lane supply independent background
        # features. Leave the collision keepout and both match tests intact.
        cy = scene["occupied_center_m"][1]
        zone[0][1], zone[1][1] = cy-.164, cy+.164
    scene_hull = image_hull(zone, k, optical)
    _, y, _ = scene["occupied_center_m"]
    z = scene["deck_z_m"]
    # The archived reference-pouch proxy is 164 mm wide and 250 mm tall.
    # Use a wider image exclusion for bag deformation and matching margins.
    pouch_hull = image_hull(
        [[scene["occupied_front_m"] - 0.028, y - 0.110, z - 0.02],
         [scene["board_x_m"] + 0.015, y + 0.110, z + 0.29]], k, optical,
    )
    a, b = correspondences(reference, rgb)

    def distance(hull, points):
        return np.array([cv2.pointPolygonTest(hull, tuple(pt), True) for pt in points])

    da, db = distance(scene_hull, a), distance(scene_hull, b)
    background = (da < -12) & (db < -12)
    shelf = ((da >= 0) & (db >= 0)
             & (distance(pouch_hull, a) < -6) & (distance(pouch_hull, b) < -6))
    return a, b, background, shelf


def zone_count(a, b, zone, chest, *, shelf=False):
    import numpy as np

    name, minimum, spread = ("固定貨架", 30, .15) if shelf else ("胸鏡背景", 60, .45)
    distance = np.linalg.norm(a - b, axis=1)
    stable = a[zone & (distance <= 5.0)]
    if (len(stable) < max(minimum, .6 * zone.sum())
            or np.any(np.ptp(stable, axis=0) < np.array(chest["size"][::-1]) * spread)):
        raise ValueError(f"無法核對{name}位置。5 px 內 {len(stable)}/{zone.sum()} 點，"
                         f"需至少 {minimum} 點、60% 且分布足夠。請保持停用。")
    return len(stable)


def check_fixture(rgb, k, reference, chest, scene):
    a, b, background, shelf = fixture_pairs(rgb, k, reference, chest, scene)
    return zone_count(a, b, background, chest) + zone_count(a, b, shelf, chest, shelf=True)


def fixture(folder, data):
    import cv2
    import station
    from rgb_start import color

    old = Path.home() / ".local/state/openarm-cod-grasp" / TRIAL / "active-data"
    for name, digest in FILES.items():
        if station.digest(old / name) != digest:
            raise ValueError("Changed observation reference " + name)
    if station.digest(folder / "native.urdf") != FILES["native.urdf"]:
        raise ValueError("Physical robot description changed")
    # Import only fixed workcell geometry. Never copy old feedback, plans,
    # depth frames, visibility or a claim about live free space.
    prior = json.loads((old / "request.json").read_text())
    rgb, k = color(data, "camera1")
    scene = prior["scene"]
    matches = check_fixture(rgb, k, cv2.imread(str(old / "initial.jpg")), prior["chest"], scene)
    # Keep the full surveyed pouch region occupied in the collision model.
    extra = observer_keepout(scene)
    return {
        "lift_only": True,
        "attended_observer": TRIAL,
        "fixed_reference_matches": matches,
        "chest": prior["chest"],
        "scene": prior["scene"],
        "obstacles": [*prior["obstacles"], extra],
    }


def verify_mode(req, observer):
    if observer:
        if (
            req.get("attended_observer") != TRIAL
            or req.get("lift_only") is not True
            or req.get("rgb_only") is not True
            or req.get("active") is not True
            or req.get("support_recovery")
            or req.get("synthetic_fixture")
            or req.get("perception")
            or "slots" in req
            or "right_transfer" in req
        ):
            raise ValueError("Missing or mismatched empty observer request")
    elif req.get("lift_only") or "attended_observer" in req:
        raise ValueError("Observation data cannot authorize pickup")


def survey_goals(center):
    import numpy as np

    # Wrist-only turns around a common pivot leave scale poorly constrained.
    # Keep joint 6 at center. The isolated roll repeatedly broke RGB/FK agreement.
    for shoulder, pitch, yaw in (
        (-0.09, 0, -0.18), (-0.06, 0.16, 0), (-0.06, -0.16, 0),
        (0.09, 0, -0.18), (0.09, 0, 0.18), (0.07, 0.16, 0),
        (0, 0.20, 0), (0, -0.20, 0),
    ):
        target = np.array(center, dtype=float)
        target[[1, 4, 6]] += [shoulder, pitch, yaw]
        yield target


def survey(task, center, report):
    import numpy as np

    def stationary(i):
        task.player.wait(1.65)
        task.vision.refresh()
        if not task.vision.fresh_pair(synchronized=True):
            raise RuntimeError("Survey lost synchronized RGB")
        report("survey_stationary", index=i, pickup=False)

    stationary(0)
    goals = list(survey_goals(center))
    # Adjacent checked stops avoid seven center returns. The last two
    # exposures for validation are still selected by capture order.
    for i in (4, 1, 8, 3, 5, 6, 7, 2):
        if task.aim(i, goals[i - 1]):
            stationary(i)
    if not task.aim(0, np.asarray(center)):
        report("survey_center_unavailable", index=0)


def wait_for_return(task, report):
    from active.hand_pause import Clearance

    player, guard = task.player, task.node.hand_guard
    clear = Clearance()
    deadline = time.monotonic() + 120
    guard.return_hit = False
    guard.waiting_return = True
    try:
        while True:
            code = "RESUME-" + secrets.token_hex(2).upper()
            player.lease.resume = None
            report("observer_raised", return_code=code, pickup=False, dual_rgb=True)
            print(f"空手觀察完成。確認回程、支撐和線材淨空後輸入 {code} 回垂姿。RED 中止，危急時實體急停。", flush=True)
            while time.monotonic() < deadline:
                player.wait(0.04)
                if guard.return_hit:
                    report("observer_return_blocked", pickup=False)
                    print("觀察位偵手，舊回程碼失效。保持原位，等待雙鏡確認清空。", flush=True)
                    clear.reset()
                    while time.monotonic() < deadline:
                        guard.return_hit = False
                        player.wait(0.04)
                        _, velocity = player.feedback(observe=False)
                        if not task.vision.fresh_pair(synchronized=True):
                            raise RuntimeError("Lost RGB while awaiting return")
                        if clear.update(time.time_ns(), guard.last, guard.sam_stamp,
                                        guard.return_hit or guard.present or
                                        max(map(abs, velocity[:-1])) > 0.045):
                            break
                    break
                if player.lease.resume == code.encode():
                    return
            if time.monotonic() >= deadline:
                raise RuntimeError("Observer return not confirmed. Holding position")
    finally:
        guard.waiting_return = False
        player.lease.resume = None


def observe_and_return(task, view, report, *, survey_rgb=False):
    """Use the live checked lift, wait for an explicit return, revalidate reverse."""
    player = task.player
    if task.node.mock or player.grip is not None or task.loaded:
        raise RuntimeError("Observer trial requires an empty physical arm")
    task.node.hand_guard.observing = True
    task.vision.watch_wrist = True
    path = view["path"]
    task.move("left_observe", "left", path[1:])
    task.vision.require_wrist = True
    task.vision.refresh()
    if not task.vision.fresh_pair(synchronized=True):
        raise RuntimeError("Raised RGB missing or covered. Holding position")
    if survey_rgb:
        survey(task, path[-1], report)
    wait_for_return(task, report)
    task.node.hand_guard.check()
    task.vision.require_wrist = False
    # A previous sweep is only a seed. After an alternate viewpoint the return
    # must start at this measured pose.
    import numpy as np

    if survey_rgb:
        if not task.aim(-1, np.asarray(task.rest[:7])):
            raise RuntimeError("No checked return from the current observer pose")
    else:
        back = list(reversed(path[1:-1])) + [list(task.rest[:7])]
        task.move("left_aim", "left", back)
    return "observer_returned"
