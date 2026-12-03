"""Translate shelf references by the measured pinch along the printed pouch."""
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

LENGTH_M = .168
MAX_OFFSET_M = .016


class ObservationPending(ValueError):
    """Another stationary RGB-D observation can resolve the current ambiguity."""


def lift_slip(before, after):
    """Estimate seal movement relative to the gripper during a straight lift."""
    a, b = np.asarray(before), np.asarray(after)
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    if not np.isfinite([ra,rb]).all() or not (.065 < min(ra,rb) <= max(ra,rb) < .16):
        raise ValueError('紅封口距指尖不符已登錄的袋身尺寸')
    deg = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)), a @ b)))
    radial = float(abs(ra-rb))
    if deg > 18. or radial > .014:
        raise ValueError(f'抬起後袋子相對夾爪位移過大，保持夾持。紅封口偏轉 {deg:.1f}°、徑向差 {radial*1000:.1f} mm')
    scale = max(.70, 1. - .025 * max(0., deg-5.) - 10.*max(0.,radial-.004))
    return deg, radial, scale


def observed_height(cap_points, tip, long_axis):
    """The red cap is the end opposite the bottom weld. All inputs use base metres."""
    pts = np.asarray(cap_points, dtype=float)
    axis = np.asarray(long_axis, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 16 or not np.isfinite(pts).all():
        raise ObservationPending('紅封口深度點不足')
    if not np.isclose(np.linalg.norm(axis), 1., atol=1e-4):
        raise ValueError('invalid long axis')
    along = (pts - np.asarray(tip)) @ axis
    return float(LENGTH_M - np.quantile(along, .97))


def seat_shift(packet, nominal_offset, samples):
    """Map a longitudinal grasp error to all three coordinates on the leaning shelf."""
    values = np.asarray(samples, dtype=float)
    if len(values) < 3 or not np.isfinite(values).all() or np.ptp(values) > .004:
        raise ObservationPending('夾取高度需要三筆一致的紅封口深度')
    nominal = LENGTH_M/2 + nominal_offset[2]
    delta = float(np.median(values)) - nominal
    if abs(delta) > MAX_OFFSET_M:
        raise ValueError(f'grasp-height difference {delta*1000:.1f} mm outside verified correction range')
    ref = packet['precision']
    axis = np.asarray(packet['feed_rotation'])[:, 2]
    direction = np.asarray(ref['seat'])[:3,:3] @ np.asarray(ref['pickup'])[:3,:3].T @ axis
    return delta * direction


def shifted_joints(q, offset, tip, limits, *, joint_bound=.30, seat=False, rotation=None):
    if rotation is None and np.linalg.norm(offset) < .00025:
        return tuple(q)
    target = np.asarray(q, dtype=float)
    nominal = tip(target)
    goal = nominal[:3,3] + offset
    orientation = nominal[:3,:3] if rotation is None else rotation
    weight = .13
    def residual(arm):
        pose = tip(np.r_[target[:7], arm, target[-1]])
        angle = Rotation.from_matrix(pose[:3,:3] @ orientation.T).as_rotvec()
        return np.r_[pose[:3,3]-goal, weight*angle, .0015*(arm-target[7:14])]
    lo, hi = np.asarray(limits[7:14]).T
    prior = target[7:14]
    fit = least_squares(residual, prior, bounds=(np.maximum(lo, prior-joint_bound), np.minimum(hi, prior+joint_bound)),
                        max_nfev=36, gtol=1e-9)
    err = residual(fit.x)
    angle_limit = np.deg2rad(.5)
    if seat and np.linalg.norm(err[:3]) > .0008:
        # Near a wrist limit preserve seam height with a small change in wrist
        # attitude, bounded by the existing two-degree seating tolerance.
        weight, angle_limit = .047, np.deg2rad(1.8)
        fit = least_squares(residual, fit.x, bounds=(np.maximum(lo,prior-joint_bound),np.minimum(hi,prior+joint_bound)),
                            max_nfev=36, gtol=1e-9)
        err = residual(fit.x)
    if np.linalg.norm(err[:3]) > .0008 or np.linalg.norm(err[3:6]) > weight*angle_limit:
        raise ValueError('corrected shelf trajectory exceeds local IK range')
    return tuple(np.r_[target[:7], fit.x, target[-1]])


def adjust_stages(stages, delta, tip, limits):
    """Keep entry, seating, opening and withdrawal continuous, including a stationary release."""
    adjusted = []
    for stage in stages:
        if stage.name not in ('seat_on_shelf','release_on_shelf','withdraw_from_shelf'):
            adjusted.append(stage)
            continue
        n = len(stage.targets)
        if stage.name == 'release_on_shelf':
            fractions = np.ones(n)
        else:
            # Use distance rather than the number of exported IK knots.
            xyz = np.array([tip(q)[:3,3] for q in stage.targets])
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
            if arc[-1] < .002:
                raise ValueError('shelf approach or withdrawal has no measured travel')
            t = arc/arc[-1]
            fractions = t*t*(3.-2.*t)
            if stage.name == 'withdraw_from_shelf':
                fractions = 1.-fractions
        adjusted.append(replace(stage, targets=tuple(shifted_joints(q, w*delta, tip, limits, seat=True)
                                                      for q,w in zip(stage.targets,fractions))))
    return adjusted
