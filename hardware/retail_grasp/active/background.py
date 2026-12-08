"""Check whether a chest RGB alarm is entirely explained by a small camera shift."""

import cv2
import numpy as np

CHANGE_LEVEL = 26
ALARM_AREA = 60
# Measured on the 320 x 180 monitoring image. No scale, exposure
# adjustment or accumulation of motion relative to the previous frame.
MAX_SHIFT_PX = 2.75


def _regions(delta, mask):
    changed = ((delta > CHANGE_LEVEL) & (mask == 0)).astype("u1")
    clean = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if n == 1:
        return (0, None, clean), None
    areas = stats[:, cv2.CC_STAT_AREA]
    index = 1 + areas[1:].argmax()
    result = int(areas[index]), stats[index, :4].tolist(), clean
    if result[0] < ALARM_AREA:
        return result, None
    # Test every alarm-sized component, including ties, not just the largest.
    alarm = areas >= ALARM_AREA
    alarm[0] = False
    return result, alarm[labels]


def change_region(reference, image, mask):
    return _regions(cv2.absdiff(reference, image).max(axis=2), mask)[0]


def _motion(reference, image, excluded):
    # Keep the entire 15x15 feature window off the robot and detected changes.
    # Do not let the candidate intrusion vote for its own displacement.
    available = (cv2.dilate(excluded, np.ones((17, 17), "u1")) == 0).astype("u1")
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(gray, 220, 0.01, 8, mask=available, blockSize=5)
    if points is None or len(points) < 24:
        return None
    live = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    settings = {
        "winSize": (15, 15),
        "maxLevel": 0,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.01),
    }
    target, status, error = cv2.calcOpticalFlowPyrLK(
        gray, live, points, None, **settings
    )
    if target is None or status is None or error is None:
        return None
    # Check correspondence in both directions. Corners that slide along
    # a printed edge are unreliable evidence for camera motion.
    back, tracked, _ = cv2.calcOpticalFlowPyrLK(live, gray, target, None, **settings)
    if back is None or tracked is None:
        return None
    vectors = (target - points)[:, 0]
    valid = (status[:, 0] == 1) & (error[:, 0] < 12) & np.isfinite(vectors).all(axis=1)
    valid &= (tracked[:, 0] == 1) & (
        np.linalg.norm((back - points)[:, 0], axis=1) < 0.12
    )
    if valid.sum() < 24:
        return None
    shift = np.median(vectors[valid], axis=0)
    h, w = gray.shape
    # Estimate roll only from distributed background tracks. Constrain
    # the *whole* image, not just the displacement at its centre.
    matrix = np.c_[np.eye(2), shift]
    flow = np.broadcast_to(shift, vectors.shape)
    fit, _ = cv2.estimateAffinePartial2D(points[valid], target[valid],
                                         method=cv2.RANSAC, ransacReprojThreshold=.45)
    if fit is not None and np.isfinite(fit).all():
        theta = np.arctan2(fit[1, 0], fit[0, 0])
        if abs(theta) >= np.deg2rad(.08):
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.array([[c, -s], [s, c]])
            delta = points[:, 0] @ (rotation - np.eye(2)).T
            shift = np.median((vectors - delta)[valid], axis=0)
            matrix = np.c_[rotation, shift]
            flow = delta + shift
    corners = np.array([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    motion = corners @ matrix[:, :2].T + shift - corners
    if not .35 <= np.linalg.norm(motion, axis=1).max() <= MAX_SHIFT_PX:
        return None
    agree = valid & (np.linalg.norm(vectors - flow, axis=1) < 0.6)
    support = points[agree, 0]
    if len(support) < max(24, 0.70 * valid.sum()):
        return None
    quadrants = (support[:, 0] >= w / 2).astype(int) + 2 * (support[:, 1] >= h / 2)
    if (np.bincount(quadrants) >= 4).sum() < 3 or np.any(
        np.ptp(support, axis=0) < (0.35 * w, 0.35 * h)
    ):
        return None
    return matrix, len(support), int(valid.sum())


def chest_change(reference, image, mask):
    """Return the active region and optional diagnostics for a raw alarm."""
    raw, alarm = _regions(cv2.absdiff(reference, image).max(axis=2), mask)
    if alarm is None:
        return raw, None
    info = {"raw_px": raw[0], "raw_bbox_xywh": raw[1], "corrected": False}
    try:
        fit = _motion(reference, image, mask | raw[2])
        if fit is None:
            return raw, info
        matrix, support, total = fit
        shift = matrix[:, 2]
        info.update(
            shift_px=[round(float(v), 3) for v in shift],
            roll_deg=round(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))), 3),
            inliers=support,
            features=total,
        )
        # Compare only the original reference against the current frame.
        # Preserve the raw difference wherever the warp has no source.
        h, w = mask.shape
        aligned = cv2.warpAffine(
            reference,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        residual = cv2.absdiff(aligned, image).max(axis=2)
        outside = cv2.warpAffine(np.ones((h, w), "f4"), matrix, (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) < 1
        residual[outside] = cv2.absdiff(reference[outside], image[outside]).max(axis=1)
        remaining, _ = _regions(residual, mask)
        peak = int(residual[alarm].max())
        info.update(residual_px=remaining[0], peak_at_alarm=peak)
        # Test every component again after alignment. Never merge unexplained
        # motion into the background. A genuine intrusion superimposed on
        # moving print must still reach the 3D planner on this very frame.
        if remaining[0] >= ALARM_AREA:
            return remaining, info
        # A small number of isolated interpolation errors on high-contrast
        # edges may survive. Do not allow even a 3x3 unexplained patch in a
        # raw alarm to disappear just because registration split it up.
        unexplained = alarm & (residual > CHANGE_LEVEL)
        info["unexplained_px"] = int(unexplained.sum())
        patch = cv2.erode(
            unexplained.astype("u1"),
            np.ones((3, 3), "u1"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if not patch.any():
            info["corrected"] = True
            return remaining, info
    except cv2.error:
        info["fit_error"] = True
    return raw, info
