"""Named joint-space path from the Isaac Sim 4.5 cod_snack GPU episode, seed 7303."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from xml.etree import ElementTree

SIDES = ('left', 'right')
ARM = {s: tuple(f'openarm_{s}_joint{i}' for i in range(1, 8)) for s in SIDES}
FINGER = 'openarm_right_finger_joint1'
LEFT_FINGER = 'openarm_left_finger_joint1'
JOINTS = ARM['left'] + ARM['right'] + (FINGER,)
REST_LIMIT_MARGIN = math.radians(.5)
# The largest supported boundary residual in the four incident traces was
# 0.002480 rad. Use this tighter band to verify recovery and sample stability.
REST_ENCODER_BAND = .0025


CONTROLLER = {'left': 'left_joint_trajectory_controller', 'right': 'right_joint_trajectory_controller'}
GRIPPER = 'right_gripper_controller'
SHELF = json.loads(Path(__file__).with_name('shelf-route.json').read_text())
RECORDED = {name: tuple(tuple(row['q']) for row in knots) for name, knots in SHELF['segments'].items()}

# Reset, first inspect_hold, and approach from the named DOFs in geometry-trace.npz.
# The gripper command during the simulated pinch was 0.0002 m per finger.
LEFT_START = (-.02, -.37, .05, 1.5, -.04, 0., 0.)
LEFT_VIEW = (-.060221, -.290540, .050388, 1.639309, -.040371, -.128709, -.000252)
RIGHT_START = (.738854, 1.276536, -1.570794, 1.651181, .171537, .409560, -.410360)
APPROACH = (
    (.694504, 1.189376, -1.570699, 1.539793, .143283, .372120, -.377603),
    (.656232, 1.101305, -1.570536, 1.419974, .117318, .340768, -.339006),
    (.623866, 1.012257, -1.570557, 1.291482, .093403, .314331, -.294045),
    (.595122, .917406, -1.570626, 1.147225, .069882, .290498, -.240059),
)
OPEN = .044
PINCH = .0002


@dataclass(frozen=True)
class Stage:
    name: str
    targets: tuple
    packet: int = 0


def joint_limits(xml):
    root = ElementTree.fromstring(xml)
    limits = []
    for name in JOINTS:
        joint = root.find(f"./joint[@name='{name}']")
        expected_type = 'prismatic' if name == FINGER else 'revolute'
        limit = joint.find('limit') if joint is not None else None
        if limit is None or joint.get('type') != expected_type:
            raise RuntimeError('missing physical joint or incorrect units for ' + name)
        lo, hi = (float(limit.get(k, 'nan')) for k in ('lower', 'upper'))
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise RuntimeError('invalid physical joint limits for ' + name)
        limits.append((lo, hi))
    return tuple(limits)


def supported_arm_command(pose, limits, previous=None):
    """Map only measured rotary positions at supported rest to legal JTC targets."""
    names = JOINTS[:-1]
    if len(pose) != len(names) or len(limits) != len(names) or (previous is not None and len(previous) != len(names)):
        raise RuntimeError('supported start requires 14 measured rotary joints and their limits')
    target = []
    for i, (name, q, (lo, hi)) in enumerate(zip(names, pose, limits)):
        readings = (q,) if previous is None else (previous[i], q)
        for sample in readings:
            if not math.isfinite(sample) or not lo - REST_LIMIT_MARGIN <= sample <= hi + REST_LIMIT_MARGIN:
                raise RuntimeError(f'{name} 支撐起點實測 {sample:.6f} rad，範圍 [{lo:.6f}, {hi:.6f}] rad，'
                                   '啟動時最多容許偏出 0.5°。')
        bounded = min(hi, max(lo, q))
        if bounded != q and previous is not None and abs(q - previous[i]) > REST_ENCODER_BAND:
            raise RuntimeError(f'{name} 支撐起點兩筆讀值仍在移動 ({previous[i]:.6f}, {q:.6f} rad)。')
        target.append(bounded)
    return tuple(target)


def cycle(left_rest, right_rest, finger_rest):
    def pose(left, right, opening):
        return tuple(left) + tuple(right) + (opening,)

    # Turn the upper arms first, then flex the elbows while lifting. This avoids
    # sweeping the extended arms sideways against their full gravity moment.
    left_turn, right_turn = list(left_rest), list(right_rest)
    left_turn[0], left_turn[2], right_turn[2] = .30, .90, -1.25
    left_bent, right_bent = left_turn.copy(), right_turn.copy()
    left_bent[1], left_bent[3] = -.65, 1.72
    right_bent[1], right_bent[3] = .90, 1.72
    return (
        Stage('turn_at_rest', (pose(left_turn, right_turn, finger_rest),)),
        Stage('fold_and_raise', (pose(left_bent, right_bent, finger_rest),)),
        Stage('isaac_start', (pose(LEFT_START, RIGHT_START, OPEN),)),
        Stage('left_alternate_view', (pose(LEFT_VIEW, RIGHT_START, OPEN),)),
        Stage('right_approach', tuple(pose(LEFT_VIEW, q, OPEN) for q in APPROACH)),
        Stage('grasp', (pose(LEFT_VIEW, APPROACH[-1], PINCH),)),
        Stage('lift', tuple(pose(LEFT_VIEW, q, PINCH) for q in RECORDED['lift'][1:])),
        Stage('carry_to_shelf', tuple(pose(LEFT_VIEW, q, PINCH) for q in RECORDED['carry'][1:])),
        Stage('seat_on_shelf', tuple(pose(LEFT_VIEW, q, PINCH) for q in RECORDED['place'][1:])),
        Stage('release_on_shelf', (pose(LEFT_VIEW, RECORDED['place'][-1], OPEN),)),
        Stage('withdraw_from_shelf', tuple(pose(LEFT_VIEW, q, OPEN) for q in RECORDED['withdraw'][1:])),
        # Clear the deposited package before crossing back over the high transfer corridor.
        Stage('return_over_tray', tuple(pose(LEFT_VIEW, q, OPEN) for q in
                                        (*reversed(RECORDED['carry'][:-1]), RIGHT_START))),
        Stage('restore_view', (pose(LEFT_START, RIGHT_START, OPEN),)),
        Stage('fold_for_return', (pose(left_bent, right_bent, OPEN),)),
        Stage('lower_arms', (pose(left_turn, right_turn, OPEN),)),
        Stage('natural_rest', (pose(left_rest, right_rest, OPEN),)),
    )
