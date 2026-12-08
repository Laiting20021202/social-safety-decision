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


def fixture_prints(first, candidates):
    """Empty survey only. Keep the full union out of background matching."""
    import cv2
    import numpy as np
    from itertools import combinations

    polys = [p for p, _ in candidates]
    if not polys or any(not np.isfinite(p).all() for p in polys):
        raise ValueError("Missing fixture print")
    supported = polys
    pairs = list(combinations(polys, 2))
    gaps = [np.linalg.norm(a.mean(0) - b.mean(0)) for a, b in pairs]
    if gaps and max(gaps) > 16:
        # A flexible bag can distort the homography at one template size.
        # Require a tight pair plus strong support and overlap at all scales.
        if len(polys) != 3 or min(gaps) > 8 or min(n for _, n in candidates) < 40:
            raise ValueError("inconsistent pouch candidates")
        supported = pairs[int(np.argmin(gaps))]
        for a, b in pairs:
            area, _ = cv2.intersectConvexConvex(a, b)
            union = cv2.contourArea(a) + cv2.contourArea(b) - area
            if not (union > 0 and 0.60 * union <= area <= union):
                raise ValueError("distinct fixture pouch projections")
    if any(np.max(np.linalg.norm(first - p, axis=1)) > 55 for p in supported):
        raise ValueError("Pouch outside the fixed observer keep-out")
    return np.vstack(polys)


def check_fixture(rgb, k, reference, chest):
    import numpy as np
    from rgb_start import correspondences
    from scene import print_candidates, printed_face

    if list(rgb.shape[:2]) != chest["size"] or not np.allclose(k, chest["K"], atol=0.1):
        raise ValueError("Chest resolution or lens calibration changed")
    a, b = correspondences(reference, rgb)
    first = printed_face(reference)[0]
    current = fixture_prints(first, print_candidates(rgb))

    def background(points, poly):
        lo, hi = poly.min(axis=0) - 25, poly.max(axis=0) + 45
        return np.any((points < lo) | (points > hi), axis=1)

    keep = background(a, first) & background(b, current)
    a, b = a[keep], b[keep]
    stable = a[np.linalg.norm(a - b, axis=1) <= 5.0]
    if len(stable) < max(60, 0.6 * len(a)) or np.any(
        np.ptp(stable, axis=0) < np.array(chest["size"][::-1]) * 0.45
    ):
        raise ValueError("無法核對固定貨架與胸鏡位置。請保持停用。")
    return len(stable)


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
    matches = check_fixture(
        rgb, k, cv2.imread(str(old / "initial.jpg")), prior["chest"]
    )
    # Treat the union of the old and shifted packet region as occupied.
    # The RGB test establishes consistency only, never a free-space claim.
    scene = prior["scene"]
    _, y, _ = scene["occupied_center_m"]
    z = scene["deck_z_m"]
    extra = [
        [scene["occupied_front_m"] - 0.05, y - 0.18, z - 0.02],
        [scene["board_x_m"] + 0.03, y + 0.18, z + 0.30],
    ]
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
    for shoulder, roll, pitch, yaw in (
        (-0.09, 0, 0, -0.18), (0, 0.14, 0.14, 0), (0, 0.14, -0.14, 0),
        (0.09, 0, 0, -0.18), (0.09, 0, 0, 0.18), (0, 0.18, 0, 0),
        (0, 0, 0.20, 0), (0, 0, -0.20, 0),
    ):
        target = np.array(center, dtype=float)
        target[[1, 5, 4, 6]] += [shoulder, roll, pitch, yaw]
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
    for i, target in enumerate(survey_goals(center), 1):
        if not task.aim(i, target):
            continue
        stationary(i)
        if not task.aim(0, np.asarray(center)):
            report("survey_center_unavailable", index=i)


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
    code = "RESUME-" + secrets.token_hex(2).upper()
    player.lease.resume = None
    report("observer_raised", return_code=code, pickup=False, dual_rgb=True)
    print(
        f"觀察位保持。雙鏡偵手中，尚無一般物體 3D 避障。確認回程、支撐和線材淨空後輸入 {code} 回垂姿。RED 中止，危急時實體急停。",
        flush=True,
    )
    deadline = time.monotonic() + 120
    while player.lease.resume != code.encode():
        if time.monotonic() > deadline:
            raise RuntimeError("Observer return not confirmed. Holding position")
        player.wait(0.04)
    player.lease.resume = None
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
