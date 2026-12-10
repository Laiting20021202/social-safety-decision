"""Shared Isaac and NUC time-aligned hand/robot overlap. No motion authority."""

import numpy as np

HORIZON = 0.48
MAX_AGE_NS = 450_000_000


def volume_overlap(robot, centers):
    return (
        (robot[:, :, 0] <= centers[:, None, 1])
        & (robot[:, :, 1] >= centers[:, None, 0])
    ).all(axis=-1)


def forecast(robot, seconds, hands, *, observations_old_s=0.0):
    """Test time-aligned hand and robot sweeps, including the interval between knots."""
    if len(robot) != len(seconds) or len(robot) < 2:
        raise ValueError("A timed robot sweep needs at least two poses")
    stamps = np.asarray(seconds, float)
    if stamps[0] != 0 or (np.diff(stamps) <= 0).any() or not np.isfinite(stamps).all():
        raise ValueError("Invalid trajectory sample times")
    lower = np.minimum(robot[:-1, :, 0], robot[1:, :, 0])
    upper = np.maximum(robot[:-1, :, 1], robot[1:, :, 1])
    swept = np.stack((lower, upper), axis=2)
    t = stamps + observations_old_s
    earliest = None
    for hand in hands:
        velocity = hand.get("velocity")
        if velocity is None:
            offset = np.zeros((len(t), 3))
            margin = 0.035 + 0.55 * t
        else:
            offset = t[:, None] * velocity
            margin = 0.035 + 0.25 * t + 0.5 * 1.5 * t * t
        bounds = hand["box"][None, :, :] + offset[:, None, :]
        hand_swept = np.stack(
            (
                np.minimum(bounds[:-1, 0], bounds[1:, 0]) - margin[1:, None],
                np.maximum(bounds[:-1, 1], bounds[1:, 1]) + margin[1:, None],
            ),
            axis=1,
        )
        conflict = np.flatnonzero(volume_overlap(swept, hand_swept).any(axis=1))
        if len(conflict):
            hit = float(stamps[conflict[0]])
            earliest = hit if earliest is None else min(earliest, hit)
    return earliest


def verified(packet, stamps, now_ns):
    """A fast camera heartbeat cannot renew an old 3D observation."""
    if not isinstance(packet, dict) or packet.get("processed") is not True:
        raise ValueError("Missing Temporal hand geometry")
    pair = packet.get("stamps")
    if (not isinstance(pair, list) or len(pair) != 2 or any(type(t) is not int for t in pair)
            or abs(pair[0] - pair[1]) > 40_000_000
            or any(t > s or not 0 <= now_ns - t <= MAX_AGE_NS for t, s in zip(pair, stamps, strict=True))):
        raise ValueError("Stale or mismatched Temporal hand geometry")
    unknown = packet.get("unresolved")
    if not isinstance(unknown, list) or len(unknown) != 2 or any(type(x) is not bool for x in unknown):
        raise ValueError("Missing dual hand visibility")
    hands = packet.get("hands")
    if not isinstance(hands, list) or len(hands) > 32:
        raise ValueError("Invalid hand count")
    result = []
    for row in hands:
        if not isinstance(row, dict) or type(row.get("support")) is not int or row["support"] < 5:
            raise ValueError("Unsupported hand")
        box = np.asarray(row.get("box"), float)
        if (box.shape != (2, 3) or not np.isfinite(box).all() or (box[1] <= box[0]).any()
                or np.max(abs(box)) > 2):
            raise ValueError("Invalid 3D hand bounds")
        velocity = row.get("velocity")
        if velocity is not None:
            velocity = np.asarray(velocity, float)
            if velocity.shape != (3,) or not np.isfinite(velocity).all() or np.linalg.norm(velocity) > 2:
                raise ValueError("Invalid hand velocity")
        result.append(dict(box=box, velocity=velocity))
    return result, (now_ns - min(pair)) * 1e-9
