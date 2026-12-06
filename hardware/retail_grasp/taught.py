"""Native JTC stages for the registered, one-at-a-time soft-pouch fixture."""
import json
from pathlib import Path
import numpy as np

from route import PINCH, Stage


def load_route():
    return json.loads(Path(__file__).with_name('taught-route.json').read_text())


def free_wrist_turns(stages, fixture, tip_in_base):
    """Identify the empty-hand wrist turns with clearance above the deck and in front of the board."""
    result = set()
    for stage in stages:
        if stage.name != 'face_shelf' or len(stage.targets) < 2:
            continue
        points = np.asarray(stage.targets)
        segments = (np.linspace(a, b, 2 + int(np.max(np.abs(b-a))/.025))
                    for a,b in zip(points, points[1:]))
        tips = np.array([tip_in_base(q)[:3,3] for segment in segments for q in segment])
        if tips[:,2].min() >= fixture['deck_z_m'] + .12 and tips[:,0].max() <= fixture['board_x_m'] - .10:
            result.add(stage.packet)
    return result


def adaptive_stage_rate(phase, packet, loaded, free_turns):
    from trajectory_profile import guarded_arm_rate
    if phase == 'face_shelf' and not loaded and packet in free_turns:
        return guarded_arm_rate('return_wrist')
    return guarded_arm_rate(phase, loaded)


def stages_from_recording(data, rest):
    if data['frame'] != 'openarm_body_link0' or len(data['packets']) != 3:
        raise ValueError('Expected three registered packets in the OpenArm base frame')
    left, home = tuple(data['left']), tuple(data['right_start'])
    stages = [Stage('taught_start', (left + home + (rest[-1],),))]
    active_names = {
        'approach': 'right_approach', 'descend': 'right_approach', 'close': 'grasp',
        'lift': 'lift', 'carry': 'carry_to_shelf', 'align': 'carry_to_shelf',
        'seat': 'seat_on_shelf', 'press': 'seat_on_shelf', 'open': 'release_on_shelf',
        'withdraw': 'withdraw_from_shelf',
    }
    required = ('approach', 'descend', 'close', 'lift', 'carry', 'align', 'seat', 'press', 'open', 'withdraw')
    for number, packet in enumerate(data['packets'], 1):
        phases = [seg['name'] for seg in packet['segments']]
        if tuple(name for name in phases if name in required) != required or 'return_wrist' not in phases:
            raise ValueError(f'Packet {number} has incomplete or out-of-order grasp, release or return phases')
        for segment in packet['segments']:
            phase = segment['name']
            name = active_names.get(phase, phase)
            closed = phase in ('close','lift','carry','align','seat','press')
            width = PINCH if closed else segment['finger_m']
            points = tuple(left + tuple(q) + (width,) for q in segment['q'])
            if stages[-1].name == name and stages[-1].packet == number:
                points = stages.pop().targets + points[1:]
            # The first sample is the previous segment's endpoint, except when
            # the gripper changes at a stationary TCP. Preserve that command.
            unique = []
            for q in points:
                if not unique or q != unique[-1]:
                    unique.append(q)
            stages.append(Stage(name, tuple(unique), number))
    stages.append(Stage('natural_rest', (tuple(rest[:-1]) + (stages[-1].targets[-1][-1],),)))
    return tuple(stages)


if __name__ == '__main__':
    data = load_route()
    packet = data['packets'][0]
    x, y, z = packet['feed_center_m']
    print(f"底座 openarm_body_link0 座標：袋中心約 ({x:.3f}, {y:.3f}, {z:.3f}) m，架面 z={data['fixture']['deck_z_m']:.3f} m，背板 x={data['fixture']['board_x_m']:.3f} m。請先對齊白桌位置、袋面方向與貨架。")
