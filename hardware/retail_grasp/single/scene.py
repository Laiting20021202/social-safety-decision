"""Printed target, measured black shelf and RGB change evidence for the stationary trial."""

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from geometry import features, points, project
from station import ROOT
from rgb_check import change


class UnmatchedPouchPrint(ValueError):
    """No reference scale produced a valid pouch projection."""


@lru_cache(maxsize=12)
def reference_features(path, revision, width):
    template = cv2.imread(str(path))
    if template is None:
        raise ValueError("missing reference photo")
    h, w = template.shape[:2]
    ref = cv2.resize(template, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    xy, desc = features(ref)
    xy /= ref.shape[1], ref.shape[0]
    take = (xy[:, 0] > 0.207) & (xy[:, 0] < 0.80) & (xy[:, 1] > 0.045) & (xy[:, 1] < 0.95)
    return xy[take], desc[take]


def print_candidates(image, photo=None, *, widths=(270, 340, 440)):
    path = Path(photo or os.environ.get(
        "POUCH_REFERENCE", ROOT / "research/three_bag_imitation/cod_snack_reference.jpg"
    )).resolve()
    try:
        revision = path.stat().st_mtime_ns
    except FileNotFoundError as exc:
        raise ValueError("missing reference photo") from exc
    current, d = features(image)
    accepted = []
    for width in widths:
        try:
            accepted.append(match_print(current, d, reference_features(path, revision, width), image.shape))
        except ValueError:
            continue
    if not accepted:
        raise UnmatchedPouchPrint("ambiguous or occluded pouch print")
    return accepted


def printed_face(image, photo=None):
    accepted = print_candidates(image, photo)
    if max(np.linalg.norm(p.mean(0) - accepted[0][0].mean(0)) for p, _ in accepted) > 16:
        raise ValueError("inconsistent pouch candidates")
    return max(accepted, key=lambda row: row[1])


def match_print(current, d, ref, shape):
    xy, desc = ref
    hits = {}
    for m, n in cv2.BFMatcher().knnMatch(d, desc, k=2):
        if m.distance < 0.77 * n.distance and (
            m.trainIdx not in hits or hits[m.trainIdx].distance > m.distance
        ):
            hits[m.trainIdx] = m
    if len(hits) < 12:
        raise ValueError("no registered cod pouch print")
    a, b = xy[list(hits)], current[[m.queryIdx for m in hits.values()]]
    H, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None or mask.sum() < 12 or np.min(np.ptp(a[mask.ravel() > 0], axis=0)) < 0.20:
        raise ValueError("ambiguous or occluded pouch print")
    corners = np.array([[[0.198, 0.039], [0.808, 0.039], [0.808, 0.962], [0.198, 0.962]]], dtype="f4")
    poly = cv2.perspectiveTransform(corners, H)[0]
    if (
        not cv2.isContourConvex(poly)
        or cv2.contourArea(poly) < 900
        or not np.isfinite(poly).all()
        or np.min(poly) < 1
        or np.any(poly >= np.array(shape[1::-1]) - 1)
    ):
        raise ValueError("pouch projection truncated or degenerate")
    # Reject a second supported instance instead of guessing which print is the destination.
    outside = np.array([cv2.pointPolygonTest(poly, tuple(p), True) < -8 for p in b])
    if outside.sum() >= 12:
        other, valid = cv2.findHomography(a[outside], b[outside], cv2.RANSAC, 3.0)
        if (
            other is not None
            and valid.sum() >= 12
            and np.min(np.ptp(a[outside][valid.ravel() > 0], axis=0)) > 0.20
        ):
            raise RuntimeError("multiple chest prints, ambiguous occupied slot")
    return poly, int(mask.sum())


def check_reference(chest, wrist, poly, wrist_poly, chest_from_wrist):
    """Compare corresponding printed regions in 3-D, not just two matches of the same SKU."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="f4")
    sample = np.mgrid[0.2:0.81:0.1, 0.2:0.81:0.1].reshape(2, -1).T.astype("f4")[None]

    def sample_print(view, quad):
        homography = cv2.getPerspectiveTransform(unit, np.asarray(quad, dtype="f4"))
        uv = cv2.perspectiveTransform(sample, homography)[0]
        return points(view, uv)

    a, b = sample_print(chest, poly), sample_print(wrist, wrist_poly)
    good = (a[:, 2] > 0.16) & (a[:, 2] < 1.2) & (b[:, 2] > 0.16) & (b[:, 2] < 1.2)
    if good.sum() < 22:
        raise ValueError("not enough common print depth")
    residual = np.linalg.norm(a[good] - project(chest_from_wrist, b[good]), axis=1)
    p80 = float(np.quantile(residual, 0.80))
    if not np.isfinite(p80) or p80 > 0.025:
        raise ValueError("the two printed pouches do not agree in 3-D")
    return dict(samples=int(good.sum()), p80_mm=round(p80 * 1000, 2))


def shelf(view, base, poly):
    img, z, _ = view
    h, w = z.shape
    y, x = np.mgrid[:h:2, :w:2]
    uv = np.c_[x.ravel(), y.ravel()]
    xyz = project(base, points(view, uv))
    valid = (z[::2, ::2].ravel() > 0.16) & (z[::2, ::2].ravel() < 1.2)
    in_print = cv2.fillConvexPoly(np.zeros((h, w), "u1"), poly.round().astype("i4"), 1)
    inside = cv2.erode(in_print, np.ones((15, 15), "u1"))[::2, ::2].ravel().astype(bool)
    packet = xyz[valid & inside]
    if len(packet) < 160 or np.ptp(packet[:, 2]) < 0.07:
        raise ValueError("insufficient aligned pouch depth")
    center = np.median(packet, axis=0)
    dark = (np.max(img[::2, ::2], axis=2).ravel() < 110) & ~in_print[::2, ::2].ravel().astype(bool)
    near = (
        (xyz[:, 0] > center[0] - 0.26)
        & (xyz[:, 0] < center[0] + 0.055)
        & (abs(xyz[:, 1] - center[1]) < 0.32)
    )
    below = (xyz[:, 2] < center[2] - 0.035) & (xyz[:, 2] > center[2] - 0.20)
    candidates = xyz[valid & dark & near & below]
    if len(candidates) < 300:
        raise ValueError("shelf surface missing")
    hist, edges = np.histogram(candidates[:, 2], bins=np.arange(-0.10, 0.51, 0.005))
    level = edges[hist.argmax()] + 0.0025
    deck = candidates[abs(candidates[:, 2] - level) < 0.009]
    if len(deck) < 300 or np.min(np.ptp(deck[:, :2], axis=0)) < 0.075:
        raise ValueError("shelf support area unresolved")
    low, high = np.quantile(deck, [0.02, 0.98], axis=0)
    height = float(np.median(deck[:, 2]))
    # Measure the board behind the print from a separate set of upright returns.
    above = (xyz[:, 2] > height + 0.04) & (xyz[:, 2] < height + 0.27)
    behind = (xyz[:, 0] > center[0] + 0.008) & (xyz[:, 0] < center[0] + 0.14)
    board = xyz[valid & above & behind & near & ~in_print[::2, ::2].ravel().astype(bool)]
    if len(board) < 200:
        raise ValueError("unresolved backboard")
    board_x = float(np.median(board[:, 0]))
    if (
        np.quantile(abs(board[:, 0] - board_x), 0.75) > 0.025
        or np.ptp(board[:, 1]) < 0.08
        or not 0.055 < center[2] - height < 0.18
        or not low[1] < center[1] < high[1]
    ):
        raise ValueError("target and support geometry disagree")
    front = float(np.quantile(packet[:, 0], 0.04))
    # Project foreground components only within the observed shelf corridor.
    x, y, z_base = xyz.T
    corridor = (x > 0.07) & (x < board_x - 0.035) & (y > low[1] - 0.08) & (y < high[1] + 0.04)
    ref = (x > front - 0.018) & (abs(y - center[1]) < 0.094)
    mask = valid & corridor & ~ref & (z_base > height + 0.022) & (z_base < height + 0.42)
    obstacles = components(mask.reshape(z[::2, ::2].shape), xyz)
    return dict(
        obstacles=obstacles,
        occupied_center_m=center.tolist(),
        board_x_m=board_x,
        deck_z_m=height,
        visible_bounds_m=[low[:2].tolist(), high[:2].tolist()],
        occupied_front_m=front,
        points=dict(print=len(packet), deck=len(deck), board=len(board)),
    )


def components(mask, xyz):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    bounds = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 12:
            continue
        cluster = xyz[(labels == i).ravel()]
        bounds.append([(cluster.min(0) - 0.003).tolist(), (cluster.max(0) + 0.003).tolist()])
    if len(bounds) > 30:
        raise ValueError("fragmented shelf observations")
    return bounds


def support_map(view, base, scene):
    image, z, _ = view
    v, u = np.mgrid[: len(z) : 2, : z.shape[1] : 2]
    xyz = project(base, points(view, np.c_[u.ravel(), v.ravel()]))
    deck = xyz[
        (abs(xyz[:, 2] - scene["deck_z_m"]) < 0.009)
        & (z[::2, ::2].ravel() > 0.16)
        & (image[::2, ::2].max(2).ravel() < 110)
    ]
    cells, counts = np.unique(np.floor(deck[:, :2] / 0.01).astype(int), axis=0, return_counts=True)
    return [slot for slot in slots(scene) if support(deck, slot)], cells[counts >= 5].tolist()


def support(deck, slot):
    x, y = slot[:2]
    counts = np.histogram2d(
        deck[:, 0], deck[:, 1], bins=(2, 6), range=[[x - 0.020, x + 0.020], [y - 0.075, y + 0.075]]
    )[0]
    return bool(counts.min() >= 12)


def slots(scene):
    """One lane, back to front. The rear reference packet is never a release target."""
    lo, hi = np.asarray(scene["visible_bounds_m"])
    x0, y, _ = scene["occupied_center_m"]
    first = min(x0 - 0.065, scene["occupied_front_m"] - 0.045, hi[0] - 0.025)
    for dx in (0.0, 0.015, 0.030, 0.045, 0.060):
        x = first - dx
        if lo[0] + 0.024 <= x <= hi[0] - 0.024 and lo[1] + 0.075 <= y <= hi[1] - 0.075:
            yield [x, y, scene["deck_z_m"] + 0.100]


def rgb_guard(data, name):
    ts = np.r_[data[name + "_stamps"][0], data[name + "_rgb_ns"]]
    if len(ts) < 4 or np.any(np.diff(ts) <= 0) or not np.isfinite(ts).all():
        raise ValueError("invalid RGB sequence")
    baseline = cv2.imdecode(data[name + "_jpeg"], 1)
    counts = [change(baseline, cv2.imdecode(data[f"{name}_rgb_{i}"], 1)) for i in range(len(ts) - 1)]
    gap = float(np.max(np.diff(ts)) * 1e-6)
    live = bool(data[name + "_live_hold"]) if name + "_live_hold" in data else None
    return dict(
        live_hold=live,
        frames=len(counts),
        fps=round(1e9 * (len(ts) - 1) / (ts[-1] - ts[0]), 2),
        max_gap_ms=round(gap, 2),
        peak_changed_pixels=max(counts),
        hold=bool(live or max(counts) >= 60 or gap > 200),
    )


def stationary_print(image, data, photo=None):
    """Disambiguate the original exposure using later, individually strict detections."""
    try:
        return printed_face(image, photo)
    except ValueError as exc:
        unmatched = isinstance(exc, UnmatchedPouchPrint)
        if (not unmatched and str(exc) != "inconsistent pouch candidates") or rgb_guard(data, "camera1")["hold"]:
            raise
    if unmatched:
        proposals = print_candidates(image, photo, widths=(305, 355, 390))
    else:
        proposals = print_candidates(image, photo)
    if not unmatched and len(proposals) == 2 and min(n for _, n in proposals) >= 40:
        # One reference scale failed. Keep both original projections and
        # test the two intermediate widths on the same depth-paired frame.
        proposals = proposals + print_candidates(image, photo, widths=(305, 390))
    if len(proposals) < 3 or min(n for _, n in proposals) < 40:
        raise ValueError("insufficient print consensus")
    # Never transfer a later image's coordinates into the pointmap.
    # A second well-supported instance from match_print is a hard RuntimeError.
    support = []
    k, d = data["camera1_K"], data["camera1_D"]
    for i in np.unique(np.linspace(0, len(data["camera1_rgb_ns"]) - 1, 8, dtype=int)):
        im = cv2.imdecode(data[f"camera1_rgb_{i}"], 1)
        if im is None or im.shape != image.shape:
            raise ValueError("invalid stationary print frame")
        try:
            poly, n = printed_face(cv2.undistort(im, k, d) if np.any(d) else im, photo)
        except ValueError:
            continue
        if n >= 40:
            support.append(poly)
    if len(support) < 3:
        raise ValueError("no repeated stable pouch print")
    center = np.median(np.stack(support).mean(axis=1), axis=0)
    if any(np.linalg.norm(p.mean(0) - center) > 16 for p in support):
        raise ValueError("moving or ambiguous stationary print")
    good = [(p, n) for p, n in proposals if np.linalg.norm(p.mean(0) - center) <= 16]
    if len(good) < 2:
        raise ValueError("print disagrees with stationary observations")
    best = max(good, key=lambda item: item[1])
    for p in [p for p, _ in proposals] + support:
        area = cv2.intersectConvexConvex(p, best[0])[0]
        union = cv2.contourArea(p) + cv2.contourArea(best[0]) - area
        if not (union > 0 and 0.60 * union <= area <= union * 1.00001):
            raise ValueError("multiple stationary print projections")
    return best
