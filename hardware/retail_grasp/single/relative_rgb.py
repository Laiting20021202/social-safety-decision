"""Replay archived dual RGB and FK. Never install a mount or contact the robot."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from rgb_mount import color, record, seed, station, triangulate
from fk_bundle import rays, transform, vector
from geometry import features, matches
from active.raised_check import measure


def wrist_pairs(train):
    views = []
    for row in train:
        with np.load(row["folder"] / "data.npz", allow_pickle=False) as data:
            views.append(features(color(data, "fixed_left")[0]))
    for i, j in combinations(range(len(views)), 2):
        (x, a), (y, b) = views[i], views[j]
        reverse = matches(b, a)
        links = [(p, q) for p, q in matches(a, b).items() if reverse.get(q) == p]
        if len(links) < 32:
            continue
        p, q = np.array(links).T
        u, v = x[p], y[q]
        _, mask = cv2.findFundamentalMat(u, v, cv2.USAC_MAGSAC, 1., .999)
        if mask is not None and mask.sum() >= 32:
            keep = mask.ravel() != 0
            yield i, j, u[keep], v[keep]


def refine(train, base, hand, pairs):
    """Balance wrist/wrist and chest/wrist constraints by observation count."""
    fk = np.stack([row["h"] for row in train])
    k = train[0]["ks"]
    cross = [(rays(r["a"], r["k"]), rays(r["b"], k)) for r in train]
    side = [(i, j, rays(u, k), rays(v, k)) for i, j, u, v in pairs]
    if {i for a, b, *_ in side for i in (a, b)} != set(range(len(train))):
        raise ValueError("Incomplete wrist track coverage")
    weight = np.sqrt(sum(len(a) for a, _ in cross) / sum(len(a) for _, _, a, _ in side))
    kinv = np.linalg.inv(k)

    def residual(t, a, b):
        lines = np.cross(t[:3, 3], a @ t[:3, :3].T)
        norm = np.linalg.norm((lines @ kinv)[:, :2], axis=1)
        if np.min(norm) < 1e-12:
            raise ValueError("Degenerate wrist baseline")
        return (b * lines).sum(1) / norm

    def cost(x):
        wrist = fk @ transform(x[6:])
        inv = np.linalg.inv(wrist)
        out = [weight * residual(inv[j] @ wrist[i], a, b) for i, j, a, b in side]
        out.extend(residual(t, a, b) for t, (a, b) in zip(inv @ transform(x[:6]), cross))
        return np.concatenate(out)

    fit = least_squares(cost, np.r_[vector(base), vector(hand)], loss="soft_l1", max_nfev=80)
    if not fit.success or np.linalg.matrix_rank(fit.jac) != 12:
        raise ValueError("Unobservable joint RGB fit")
    return transform(fit.x[:6]), transform(fit.x[6:])


def check(row, base, hand):
    target = row["h"] @ hand
    k, ks = row["k"], row["ks"]
    tri = triangulate(row["a"], row["b"], k, ks, base, target, image_hw=row["hw"])
    keep = tri["keep"]
    with np.load(row["folder"] / "data.npz", allow_pickle=False) as data:
        images = [color(data, name)[0] for name in ("camera1", "fixed_left")]
    try:
        support = measure(images, [(k, np.linalg.inv(base)), (ks, np.linalg.inv(target))])
    except ValueError:
        support = 0
    return dict(pose=row["folder"].name, sha256=station.digest(row["folder"] / "data.npz"),
                stereo=int(keep.sum()), matches=len(keep), raised_support=support,
                epipolar_p90_px=float(np.percentile(tri["epipolar_px"], 90)),
                consistent=bool(support and keep.sum() >= max(32, .75 * len(keep))
                                and np.ptp(row["a"][keep], axis=0).min() >= 65))


def replay(folder, external=None, *, wrist_map=False):
    rows = [record(p) for p in sorted(folder.glob("pose-*"))]
    train = rows[:-2]
    if wrist_map:
        from wrist_map import localize, measured_seed, reference_map
        base, hand = measured_seed()
        initial = dict(chest=base.tolist(), wrist=hand.tolist(), source="nominal_mount")
        if len(train) < 4:
            raise ValueError("Need at least six exposures")
    else:
        base, hand, initial = seed(rows)
    base, hand = refine(train, base, hand, wrist_pairs(train))
    report = dict(motion_authority=False, method="relative_rgb_audit", initial=initial,
                  chest_candidate=base.tolist(), wrist_candidate=hand.tolist())
    if wrist_map:
        refs = reference_map(train, hand)
    groups = {"fit": train, "held_out": rows[-2:]}
    if external is not None:
        if external.samefile(folder):
            raise ValueError("Need a separate recording")
        groups["external"] = [record(p) for p in sorted(external.glob("pose-*"))]
    for label, group in groups.items():
        if not group or any(r["hw"] != rows[0]["hw"] or r["digest"] != rows[0]["digest"]
                            or any(not np.allclose(r[k], rows[0][k]) for k in ("k", "ks"))
                            for r in group):
            raise ValueError(f"Missing or incompatible {label} data")
        report[label] = [check(r, base, hand) for r in group]
        if wrist_map and label != "fit":
            if {r["stamp"] for r in train} & {r["stamp"] for r in group}:
                raise ValueError("Training exposure in query set")
            for r, item in zip(group, report[label], strict=True):
                try:
                    corrected, stats = localize(r, refs, hand)
                    item["wrist_map"] = dict(**stats, stereo_check=check(r, base, corrected))
                except ValueError as exc:
                    item["wrist_map"] = dict(failure=str(exc))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wrist-map", action="store_true")
    parser.add_argument("--external", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = replay(args.folder, args.external, wrist_map=args.wrist_map)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    for key in ("fit", "held_out", "external"):
        if key in result:
            group = result[key]
            print(key, "fixed", sum(v["consistent"] for v in group), "/", len(group))
            if args.wrist_map and key != "fit":
                attempts = [v["wrist_map"] for v in group]
                print(key, "relocalized", sum(
                    a.get("stereo_check", {}).get("consistent", False) for a in attempts
                ), "/", len(group), "depth spread >= 10 mm",
                      sum(a.get("depth_spread_mm", 0) >= 10 for a in attempts))
    print("僅限相對幾何回放，未驗證實機距離或安裝外參。")
