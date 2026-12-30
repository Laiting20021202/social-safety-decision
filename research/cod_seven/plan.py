"""Build a motor-free, timestamped candidate from the single-round seven-step recording."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

RUN = "20261219-134859-164007"
ROUTES = {
    "RAISE": "e950898c2031bafcd1",
    "OUT": "3e7bba1cb800bb8c73",
    "LOWER": "93ab035f62468b9704",
}
MODEL = "c1d0357d89df5bda9d7e03b9a158ec18b60aac2a89b90298a0db6ebf4159d9e9"
LIMITS = np.array([0.4] * 6 + [0.32])


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recording(root, state):
    run = state / RUN
    session = json.loads((run / "session.json").read_text())
    require(
        session["pickup"] and session["hardware"] and session["mode"] == "experiment",
        RUN,
    )
    for rel in ("robot/control.py", "guard.py", "robot/permit.py", "seven_step.py"):
        require(
            sha(root / rel) == session["input_sha256"][rel], f"Source changed: {rel}"
        )
    routes = {}
    with (state / "monitor.log").open("rb") as f:
        for line in f:
            if b'"event": "route"' not in line:
                continue
            row = json.loads(line)
            if row.get("id") in ROUTES.values():
                routes[row["phase"]] = row
    require(
        {k: v["id"] for k, v in routes.items()} == ROUTES, "Missing seven-step routes"
    )
    return routes


class Robot:
    def __init__(self, root):
        urdf = root / "site/native.urdf"
        require(sha(urdf) == MODEL, "Unexpected robot model")
        self.model = m = pin.buildModelFromUrdf(str(urdf))
        self.data = m.createData()
        self.tcp = m.getFrameId("openarm_right_hand_tcp")
        self.indices = {}
        for side in ("left", "right"):
            names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
            names += [f"openarm_{side}_finger_joint{i}" for i in (1, 2)]
            self.indices[side] = [m.joints[m.getJointId(n)].idx_q for n in names]
        joint = self.indices["right"][:7]
        self.lo, self.hi = m.lowerPositionLimit[joint], m.upperPositionLimit[joint]

    def pose(self, q, finger=0.0, left=None):
        state = pin.neutral(self.model)
        state[self.indices["right"]] = np.r_[q, finger, finger]
        if left is not None:
            state[self.indices["left"][:7]] = left
        pin.framesForwardKinematics(self.model, self.data, state)
        tool = self.data.oMf[self.tcp]
        return tool.translation.copy(), Rotation.from_matrix(tool.rotation.copy())


def curve(knots):
    k = np.asarray(knots)
    return CubicHermiteSpline(k[:, 0], k[:, 1:8], k[:, 8:15])


def check_motion(k):
    dt = np.diff(k[:, 0])[:, None]
    v = k[:, 8:]
    middle = 3 * np.diff(k[:, 1:8], axis=0) / dt - v[:-1] - v[1:]
    speed = abs(np.vstack([middle, v])).max(axis=0)
    accel = abs(
        np.vstack([2 * (middle - v[:-1]) / dt, 2 * (v[1:] - middle) / dt])
    ).max()
    return max(1.0, np.max(speed / LIMITS), np.sqrt(accel / 0.65)), speed, accel


def segment(parts, left, phase, finger):
    knots = []
    duration = 0.0
    spans = {}
    for name, k in parts:
        k = k.copy()
        scale = check_motion(k)[0] * 1.03
        k[:, 0] *= scale
        k[:, 8:] /= scale
        spans[name] = float(duration)
        k[:, 0] += duration
        duration = k[-1, 0]
        if knots:
            require(np.allclose(knots[-1][-1, 1:], k[0, 1:]), f"Join at {name}")
        knots.append(k[1:] if len(knots) else k)
    k = np.vstack(knots)
    factor, peak, accel = check_motion(k)
    require(
        factor <= 1.000001 and duration <= 90.0, f"Motion bounds: {phase} {duration}"
    )
    return {
        "phase": phase,
        "finger": finger,
        "left": left,
        "knots": k.tolist(),
        "spans": spans,
        "duration": float(duration),
        "max_speed": peak.tolist(),
        "max_acceleration": float(accel),
    }


def smooth(u):
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


def build(robot, routes):
    # In the base frame the shelf normal points toward -X. Tilt the entire
    # packet, with no angled seam, and insert both pads from its right side.
    b, k, h, w = 20.0, 55.0, 0.114, 0.023
    xc, yc, high = 0.461, 0.120, 0.074
    xf, yf, zf = 0.326, -0.048, 0.270
    rise, st, back, inset, rearh = 0.028, 0.057, 0.464, 0.017, 0.042
    q3 = -1.505
    m, d, fid = robot.model, robot.data, robot.tcp
    lo, hi = robot.lo, robot.hi
    qs = np.array(
        [1.2302635, -0.0475069, -1.5077903, 0.6277273, 0.6509987, 0.6967422, -0.3393311]
    )
    require(
        routes["OUT"]["trajectory"]["joints"]
        == [f"openarm_right_joint{i}" for i in range(1, 8)],
        "Unexpected joint order",
    )
    base = Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    face = Rotation.from_euler("z", 0.0, degrees=True) * Rotation.from_euler(
        "y", -b, degrees=True
    )
    r = (
        face
        * Rotation.from_euler("z", 90.0, degrees=True)
        * Rotation.from_euler("y", k, degrees=True)
        * base
    )
    # Each legacy finger pad sits 7 mm behind the TCP along the approach axis.
    p = face.apply([0, -0.059 + w, h]) + r.apply([0, 0, 0.007])
    feed = np.array([xf, yf, zf + 0.0005])
    goal = np.array([xc, yc, 0.339 + rise])
    high_end = np.array([xc, yc, 0.339 + high])
    overhead = feed + [0, 0, 0.339 + high - feed[2]]
    pre = feed + [0, -0.071, 0]
    ret = goal + [0, -0.071, 0]
    obstacles = []

    def box(name, lo, hi):
        l, u = np.array(lo), np.array(hi)
        obstacles.append(
            {"name": name, "center": ((l + u) / 2).tolist(), "size": (u - l).tolist()}
        )

    box("shelf", [0.427, -0.35, 0.314], [0.736, 0.32, 0.339])
    box("back", [0.736, -0.35, 0.339], [0.746, 0.32, 0.65])
    box("upper", [0.427, -0.35, 0.65], [0.746, 0.32, 0.675])
    box("feed", [xf - 0.066, yf - 0.075, 0], [xf + 0.040, yf + 0.075, zf])
    rail = xf - np.tan(np.deg2rad(b)) * 0.057 - 0.0068 / np.cos(np.deg2rad(b))
    box("feed_front", [rail - 0.004, yf - 0.055, zf], [rail, yf + 0.055, zf + 0.057])
    box(
        "feed_back", [xf + 0.0009, yf - 0.055, zf], [xf + 0.011, yf + 0.055, zf + 0.011]
    )
    box(
        "front_stop",
        [0.423 + inset, yc - 0.055, 0.314],
        [0.427 + inset, yc + 0.055, 0.339 + st],
    )
    box(
        "rear_stop",
        [back, yc - 0.055, 0.339],
        [back + 0.006, yc + 0.055, 0.339 + rearh],
    )
    left = routes["OUT"]["q16"][:7]
    home = np.array(routes["OUT"]["trajectory"]["knots"][0][1:8])

    def solve(seed, xyz):
        target = xyz + p
        rt = r.as_matrix().T
        state = pin.neutral(m)
        right = robot.indices["right"][:7]

        def fun(a):
            state[right] = np.insert(a, 2, q3)
            pin.framesForwardKinematics(m, d, state)
            t = d.oMf[fid]
            return np.r_[t.translation - target, 0.2 * pin.log3(t.rotation @ rt)]

        def jac(a):
            state[right] = np.insert(a, 2, q3)
            J = pin.computeFrameJacobian(
                m, d, state, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[:, right]
            J[3:] = 0.2 * pin.Jlog3((d.oMf[fid].rotation @ rt).T) @ J[3:]
            return np.delete(J, 2, axis=1)

        res = least_squares(fun, np.delete(seed, 2), jac=jac, gtol=1e-10, max_nfev=40)
        a = np.insert(res.x, 2, q3)
        if np.linalg.norm(res.fun) > 0.00001:
            raise ValueError((xyz, res.fun, a))
        return a

    def line(a, b, sec, seed):
        pts = np.linspace(a, b, max(20, int(np.linalg.norm(a - b) / 0.004)))
        qq = []
        for pt in pts:
            seed = solve(seed, pt)
            qq.append(seed)
        f = CubicSpline(np.linspace(0, 1, len(pts)), qq)
        u = np.linspace(0.0, 1.0, int(sec * 24) + 1)
        ret = np.c_[
            u * sec,
            f(smooth(u)),
            f(smooth(u), 1) * (30 * u**2 * (1 - u) ** 2 / sec)[:, None],
        ]

        return ret, seed

    def free(a, b, sec, avoid_lip=False):
        ramp = 0.85
        t = np.linspace(0, sec, int(sec * 30) + 1)[:, None]
        edge = np.minimum(t, sec - t)
        rate = np.minimum(edge / ramp, 1.0) / (sec - ramp)
        u = np.where(edge < ramp, edge**2 / (2 * ramp), edge - ramp / 2) / (sec - ramp)
        u = np.where(t <= sec / 2, u, 1 - u)
        # Swing the empty right gripper clear of the near shelf edge.
        offset = (
            np.array([-0.132, 0.062, 0.0, 0.0, 0.0, 0.0, 0.0])
            if avoid_lip
            else np.zeros(7)
        )
        return np.c_[
            t,
            a + u * (b - a) + 4 * u * (1 - u) * offset,
            rate * ((b - a) + 4 * (1 - 2 * u) * offset),
        ]

    a = solve(qs, pre)

    first = free(home, a, 6.25, True)
    app1, q = line(pre, feed, 1.55, a)
    up = feed + [0, 0, 0.020]
    test, q = line(feed, up, 0.80, q)
    dwell = np.array([[t, *q, *np.zeros(7)] for t in (0, 0.45)])
    raised, q = line(up, overhead, 1.75, q)
    carry, q = line(overhead, high_end, 3.2, q)
    lower, q = line(high_end, goal, 1.2, q)
    retreat, q = line(goal, ret, 1.55, q)
    clear = free(q, a, 3.7)
    homeward = free(a, home, 6.25, True)
    approach_parts = [("raise_turn", first), ("approach", app1)]
    out = [
        ("lift", test),
        ("hold", dwell),
        ("rise", raised),
        ("carry", carry),
        ("lower", lower),
    ]
    back_seq = [("retreat", retreat), ("clear", clear), ("home", homeward)]
    segs = [
        segment(approach_parts, left, "APPROACH", 0.0337),
        segment(out, left, "OUT", 0.0105),
        segment(back_seq, left, "RETURN", 0.0337),
    ]
    close = segs[0]["duration"] + 0.2
    lift = close + 0.99
    release = lift + segs[1]["duration"] + 0.22
    withdraw = release + 0.94
    starts = [0.0, lift, withdraw]
    events = dict(
        close=close,
        **{n: lift + t for n, t in segs[1]["spans"].items()},
        release=release,
        retreat=withdraw,
        end=withdraw + segs[2]["duration"] + 2.0,
    )
    curves = [curve(s["knots"]) for s in segs]
    tcp = []
    for t in np.arange(0, events["end"] + 1 / 120, 1 / 120):
        i = int(np.searchsorted(starts, t, side="right")) - 1
        pt, rot = robot.pose(curves[i](min(t - starts[i], segs[i]["duration"])))
        tcp.append([t, *pt, *rot.as_quat()])
    plan = {
        "frame": "openarm_body_link0",
        "motion_authorized": False,
        "source": RUN,
        "obstacles": obstacles,
        "pouch_center": (feed + face.apply([0, 0, 0.084])).tolist(),
        "pouch_rot": face.as_matrix().tolist(),
        "segments": segs,
        "events": events,
        "tcp": tcp,
        "grip_point": [0, -0.059 + w, h - 0.084],
        "pad_center_tcp": [0, 0, -0.007],
        "target": goal.tolist(),
    }
    margin = min(
        min(
            (hi - np.array(s["knots"])[:, 1:8]).min(),
            (np.array(s["knots"])[:, 1:8] - lo).min(),
        )
        for s in segs
    )

    require(margin >= 0.01, "Joint limit")
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seven", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--state", type=Path, default=Path.home() / ".local/state/laiting-seven"
    )
    args = cli.parse_args()
    result = build(Robot(args.seven), recording(args.seven, args.state))
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(json.dumps(result["events"]))


if __name__ == "__main__":
    main()
