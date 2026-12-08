"""Consume a synchronized 3-D scene in the active controller and its simulator."""

import numpy as np

from active.metric import BASE, bounds

from active.hand_forecast import MAX_AGE_NS as MAX_MAP_AGE_NS


def scene_command(scene, capture, now_ns):
    """Only accept an observation from this run and clock, with a bounded age."""
    if scene.get("unknown_between_rays", False) is not False:
        raise ValueError("Sparse matches leave the route unobserved")
    stamp = scene["stamp_ns"]
    if (
        type(stamp) is not int
        or not 0 <= now_ns - stamp <= MAX_MAP_AGE_NS
        or scene["frame"] != BASE
        or scene["covered"] is not False
        or scene["capture_sha256"] != capture
        or not capture
    ):
        raise ValueError("Stale, hidden or unrelated Temporal reconstruction")
    bounds(scene["boxes_mm"])
    if type(scene["clear_count"]) is not int or scene["clear_count"] < 0:
        raise ValueError("Invalid Temporal observation count")
    if not scene["boxes_mm"] and scene["clear_count"] < 3:
        raise ValueError("Waiting for three independent clear reconstructions")
    return {
        k: scene[k]
        for k in (
            "capture_sha256",
            "stamp_ns",
            "frame",
            "boxes_mm",
            "covered",
            "clear_count",
        )
    }


def evaluate(request, scene, capture, now_ns, q, full_path, *, loaded):
    """Keep, reroute, or hold a measured transit. Never drop a failed path check."""
    cmd = scene_command(scene, capture, now_ns)
    current = np.asarray(q, float)
    path = np.asarray(full_path, float)
    if (
        current.shape != (15,)
        or path.ndim != 2
        or path.shape[1] != 15
        or len(path) < 2
        or not np.isfinite(path).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError("Invalid temporal transit")
    args = {"temporal_scene": cmd, "q": current.tolist()}

    def validate(pts):
        return request(
            dict(
                args,
                op="validate",
                points=pts.tolist(),
                loaded=loaded,
                raised=False,
                phase="carry_to_shelf" if loaded else "clear_shelf",
            )
        )

    try:
        checked = validate(np.vstack([current, path]))
        return {"action": "proceed", "checks": checked["checked"]}
    except ValueError as exc:
        reason = str(exc)
        if "temporal_workspace" not in reason:
            return {"action": "hold", "reason": reason}
    try:
        # Search a small number of suffix connections, then RRTConnect. The
        # worker densely checks every selected span and the replacement spline.
        candidates = np.unique(
            np.linspace(0, len(path) - 1, min(len(path), 9), dtype=int)
        )
        if loaded:
            replan = request(
                dict(args, op="refine", path=path[candidates, 7:14].tolist())
            )
        else:
            replan = request(
                dict(
                    args,
                    op="connect",
                    side="right",
                    goal=path[-1, 7:14].tolist(),
                    loaded=False,
                )
            )
        knots = np.asarray(replan["path"], float)
        if (
            knots.ndim != 2
            or knots.shape[1] != 7
            or len(knots) < 2
            or not np.allclose(knots[0], current[7:14])
            or not np.allclose(knots[-1], path[-1, 7:14])
        ):
            raise ValueError("Invalid reconnection")
        from trajectory_profile import Profile

        from active.client import curve_samples

        poses = np.tile(current, (len(knots), 1))
        poses[:, 7:14] = knots
        if not loaded:
            poses[:, -1] = path[:, -1].max()
        profile = Profile(poses[0], poses[1:], stop_at_knots=True)
        new = validate(np.asarray(curve_samples(profile)))
        return {
            "action": "reroute",
            "path": knots.tolist(),
            "checks": new["checked"],
            "reason": reason,
        }
    except ValueError as exc:
        return {"action": "hold", "reason": reason, "detour": str(exc)}
