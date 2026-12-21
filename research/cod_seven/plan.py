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
# The right seam points toward the aisle. Only the seam is angled, the print faces -X.
YAW = Rotation.from_euler("z", 35, degrees=True)
FORWARD = YAW * Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
DIRECTION = FORWARD.apply([0.0, 0.0, 1.0])
LIMITS = np.array([0.4] * 6 + [0.32])
Y = -0.080
FEED = np.array([0.310, Y, 0.400])
LAND = np.array([0.480, Y, 0.469])


def grasp_offset(thickness):
    return np.array([thickness / 2, 0.068, 0.0]) + 0.024 * DIRECTION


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

    def solve(self, q, point):
        def residual(trial):
            p, r = self.pose(trial)
            return np.r_[
                p - point, 0.18 * (r * FORWARD.inv()).as_rotvec(), 0.0005 * (trial - q)
            ]

        res = least_squares(
            residual, q, bounds=(self.lo, self.hi), gtol=1e-11, max_nfev=80
        )
        require(np.linalg.norm(res.fun[:6]) < 0.00005, f"Unreachable waypoint: {point}")
        return res.x


def fixture(deck, lip, roof):
    objects = []

    def box(name, low, high):
        low, high = np.asarray(low), np.asarray(high)
        require((high > low).all(), f"Invalid box {name}")
        objects.append(
            {
                "name": name,
                "center": ((high + low) / 2).tolist(),
                "size": (high - low).tolist(),
            }
        )

    box("shelf", [lip, -0.35, deck - 0.025], [0.736, 0.32, deck])
    box("back", [0.736, -0.35, deck], [0.746, 0.32, roof])
    box("upper", [lip, -0.35, roof], [0.746, 0.32, roof + 0.025])
    # Guides touch only the lower body. Keep the gripped side clear for withdrawal.
    box("feed", [0.235, Y - 0.115, 0], [0.385, Y + 0.095, 0.270])
    box("feed_front", [0.279, Y - 0.035, 0.270], [0.285, Y + 0.09, 0.310])
    box("feed_back", [0.335, Y - 0.035, 0.270], [0.341, Y + 0.09, 0.310])
    box("front_stop", [0.452, Y - 0.035, deck], [0.458, Y + 0.090, deck + 0.010])
    box("rear_stop", [0.504, Y - 0.035, deck], [0.510, Y + 0.090, deck + 0.170])
    return objects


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


def build(robot, routes, deck=0.339, lip=0.427, roof=0.650, thickness=0.024):
    require(np.isfinite([deck, lip, roof, thickness]).all(), "Non-finite dimension")
    require(0.016 <= thickness <= 0.028, "Check pouch thickness and guide clearance")
    require(
        0.32 <= deck <= 0.35 and 0.405 <= lip <= 0.44 and roof - deck >= 0.306,
        "Shelf outside the candidate envelope",
    )
    left = routes["OUT"]["q16"][:7]
    recorded = np.asarray(routes["OUT"]["trajectory"]["knots"])
    require(
        routes["OUT"]["trajectory"]["joints"]
        == [f"openarm_right_joint{i}" for i in range(1, 8)],
        "Unexpected joint order",
    )
    # Same measured start and positive elbow branch. Turn during the empty raise.
    home = recorded[0, 1:8]
    offset = grasp_offset(thickness)
    pick = FEED - offset
    p = pick - 0.070 * DIRECTION
    q = robot.solve(np.array([-0.5, 0.6, -0.2, 1.3, 0.12, 0.43, 1.0]), p)
    # A symmetric velocity ramp saves time on the long empty moves.
    # Keep the seven-step speed/acceleration bounds, including the wrist.
    ramp, seconds = 1.2, 5.6
    t = np.linspace(0.0, seconds, 135)[:, None]
    edge = np.minimum(t, seconds - t)
    rate = np.minimum(edge / ramp, 1.0) / (seconds - ramp)
    position = np.where(edge < ramp, edge**2 / (2 * ramp), edge - ramp / 2) / (
        seconds - ramp
    )
    u = np.where(t <= seconds / 2, position, 1.0 - position)
    first = np.c_[t, home + u * (q - home), rate * (q - home)]

    def leg(point, seconds):
        nonlocal p, q
        line = np.linspace(p, point, max(11, int(np.linalg.norm(point - p) / 0.004)))
        qs = [q]
        for x in line[1:]:
            q = robot.solve(q, x)
            qs.append(q)
        p = np.asarray(point)
        s = np.linspace(0.0, 1.0, len(line))
        f = CubicSpline(s, qs)
        u = np.linspace(0.0, 1.0, int(seconds * 20) + 1)
        return np.c_[
            u * seconds,
            f(smooth(u)),
            f(smooth(u), 1) * (30 * u**2 * (1 - u) ** 2 / seconds)[:, None],
        ]

    approach = leg(pick, 2.0)
    goal = np.array([LAND[0], Y, deck + 0.130]) - offset
    high = goal[2] + 0.028
    test = leg(pick + [0.0, 0.0, 0.020], 1.0)
    hold = np.array([[time, *q, *np.zeros(7)] for time in (0.0, 0.8)])
    rise = leg([*pick[:2], high], 2.5)
    carry = leg([*goal[:2], high], 4.5)
    lower = leg(goal + [0.0, 0.0, 0.005], 1.4)
    approach_parts = [("raise_turn", first), ("approach", approach)]
    out = [
        ("lift", test),
        ("hold", hold),
        ("rise", rise),
        ("carry", carry),
        ("lower", lower),
    ]
    retreat = leg(goal + [0.0, 0.0, 0.005] - 0.070 * DIRECTION, 2.2)
    clear = leg(pick - 0.070 * DIRECTION, 4.0)
    # Remove redundant joint drift before joining the reverse of the approach.
    delta = first[-1, 1:8] - clear[-1, 1:8]
    require(max(abs(delta)) < 0.05, "Return branch changed")
    u = clear[:, :1] / clear[-1, 0]
    clear[:, 1:8] += smooth(u) * delta
    clear[:, 8:] += 30 * u**2 * (1 - u) ** 2 / clear[-1, 0] * delta
    back = [("retreat", retreat), ("clear", clear)]
    for name, part in reversed(approach_parts[:1]):
        reverse = part[::-1].copy()
        reverse[:, 0] = part[-1, 0] - reverse[:, 0]
        reverse[:, 8:] *= -1
        back.append(("reverse_" + name, reverse))
    segments = [
        segment(approach_parts, left, "APPROACH", 0.040),
        segment(out, left, "OUT", 0.004),
        segment(back, left, "RETURN", 0.040),
    ]
    close = segments[0]["duration"] + 0.6
    lift = close + 1.8
    release = lift + segments[1]["duration"] + 0.5
    retreat_at = release + 1.6
    starts = [0.0, lift, retreat_at]
    events = dict(
        close=close,
        **{k: lift + s for k, s in segments[1]["spans"].items()},
        release=release,
        retreat=retreat_at,
        end=retreat_at + segments[2]["duration"] + 2.0,
    )
    paths = [curve(s["knots"]) for s in segments]
    tcp = []
    for t in np.arange(0, events["end"] + 1 / 60, 1 / 60):
        i = int(np.searchsorted(starts, t, side="right")) - 1
        point, rot = robot.pose(paths[i](min(t - starts[i], segments[i]["duration"])))
        tcp.append([float(t), *point, *rot.as_quat()])
    return {
        "motion_authorized": False,
        "source": RUN,
        "routes": ROUTES,
        "frame": "openarm_body_link0",
        "urdf_sha256": MODEL,
        "obstacles": fixture(deck, lip, roof),
        "pouch_size": [thickness, 0.136, 0.260],
        "pouch_center": FEED.tolist(),
        "seam": {
            "center": (-offset + 0.007 * DIRECTION).tolist(),
            "size": [0.034, 0.004, 0.260],
            "yaw_deg": 35.0,
        },
        "segments": segments,
        "events": events,
        "tcp": tcp,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seven", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--state", type=Path, default=Path.home() / ".local/state/laiting-seven"
    )
    for name, mm in {"deck": 339, "lip": 427, "roof": 650, "thickness": 24}.items():
        parser.add_argument("--" + name + "-mm", type=float, default=mm)
    args = parser.parse_args()
    dims = {k[:-3]: v / 1000 for k, v in vars(args).items() if k.endswith("_mm")}
    plan = build(Robot(args.seven), recording(args.seven, args.state), **dims)
    args.output.write_text(json.dumps(plan, allow_nan=False))
    print(json.dumps(plan["events"]))


if __name__ == "__main__":
    main()
