"""Check whether a chest RGB alarm is entirely explained by a small camera shift."""

import cv2
import numpy as np

CHANGE_LEVEL = 26
ALARM_AREA = 60
# Measured on the 320 x 180 monitoring image. No rotation, scale, exposure
# adjustment or accumulation of motion relative to the previous frame.
MAX_SHIFT_PX = 1.5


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
    target, status, error = cv2.calcOpticalFlowPyrLK(
        gray,
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        points,
        None,
        winSize=(15, 15),
        maxLevel=0,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.03),
    )
    if target is None or status is None or error is None:
        return None
    vectors = (target - points)[:, 0]
    valid = (status[:, 0] == 1) & (error[:, 0] < 12) & np.isfinite(vectors).all(axis=1)
    if valid.sum() < 24:
        return None
    shift = np.median(vectors[valid], axis=0)
    if not 0.35 <= np.linalg.norm(shift) <= MAX_SHIFT_PX:
        return None
    agree = valid & (np.linalg.norm(vectors - shift, axis=1) < 0.4)
    support = points[agree, 0]
    if len(support) < max(24, 0.70 * len(points)):
        return None
    h, w = gray.shape
    quadrants = (support[:, 0] >= w / 2).astype(int) + 2 * (support[:, 1] >= h / 2)
    if (np.bincount(quadrants) >= 4).sum() < 3 or np.any(
        np.ptp(support, axis=0) < (0.35 * w, 0.35 * h)
    ):
        return None
    return shift, len(support), len(points)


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
        shift, support, total = fit
        info.update(
            shift_px=[round(float(v), 3) for v in shift],
            inliers=support,
            features=total,
        )
        # Warp only the original reference. Preserve every live pixel and the
        # original robot mask. An alarm outside the valid overlap stays latched.
        h, w = mask.shape
        y, x = np.nonzero(alarm)
        x0, y0 = x - shift[0], y - shift[1]
        if x0.min() < 0 or y0.min() < 0 or x0.max() > w - 1 or y0.max() > h - 1:
            return raw, info
        aligned = cv2.warpAffine(
            reference,
            np.c_[np.eye(2), shift],
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        residual = cv2.absdiff(aligned, image).max(axis=2)
        remaining, _ = _regions(residual, mask)
        peak = int(residual[alarm].max())
        info.update(residual_px=remaining[0], peak_at_alarm=peak)
        # A single unexplained pixel in an original alarm, or an alarm
        # anywhere after registration, retains the original stop.
        if peak <= CHANGE_LEVEL and remaining[0] < ALARM_AREA:
            info["corrected"] = True
            return remaining, info
    except cv2.error:
        info["fit_error"] = True
    return raw, info
