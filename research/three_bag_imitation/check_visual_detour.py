"""Replay archived camera occupancy with the loaded demonstrated path in isolated MoveIt."""
import json
from pathlib import Path
import sys

import numpy as np

from stocking_planner import MoveItSession
from visible_hand_space import HandSpace


def evaluate(channel, route, out):
    path = Path(__file__).with_name('withdrawal-cells.json')
    occupancy = json.loads(path.read_text())
    route = json.loads(route.read_text())
    packet = route['packets'][0]
    carry = np.array(next(s['q'] for s in packet['segments'] if s['name']=='carry'))
    feed = np.eye(4)
    feed[:3,3], feed[:3,:3] = packet['feed_center_m'], packet['feed_rotation']
    payload = np.linalg.solve(packet['precision']['pickup'], feed)
    bridge = MoveItSession(channel)
    results = []
    for case in occupancy['cases']:
        cloud = HandSpace()
        indices = np.rint((cloud.points-cloud.lo)/cloud.spacing).astype(int)
        occupied = set(map(tuple,case['ijk']))
        cloud.occupied = np.fromiter((tuple(p) in occupied for p in indices),bool,len(indices))
        if cloud.occupied.sum()!=len(occupied):
            raise ValueError('Invalid archived voxel coordinates')
        boxes = np.array(cloud.obstacle_boxes()).reshape(-1,6).tolist()
        item = dict(source=case['source'], residual_voxels=len(occupied), conservative_boxes=len(boxes))
        try:
            route_q = bridge.plan(carry[0],carry[1:],route['left'],.008,1,payload,
                                  clear=True,unresolved_boxes=boxes,measured_film=True)
            item.update(accepted=True,method=bridge.last_result['method'],
                        checked_states=bridge.last_result['samples'],waypoints=len(route_q))
        except RuntimeError as exc:
            item.update(accepted=False,reason=str(exc))
        results.append(item)
    # Controlled comparison at the published transfer-crossing challenge.
    # This case has a known obstruction on its nominal path. The two cases
    # above retain their original camera occupancy and full demonstrated paths.
    z = HandSpace()
    z.occupied = ((z.points>=[.20633,-.23866,.17223]) & (z.points<=[.22633,-.21866,.20623])).all(1)
    boxes = np.array(z.obstacle_boxes()).reshape(-1,6).tolist()
    item = dict(source='controlled crossing on carry knots 3 through 12', residual_voxels=int(z.occupied.sum()),
                conservative_boxes=len(boxes))
    try:
        proposed = bridge.plan(carry[3],carry[4:13],route['left'],.008,1,payload,
                               clear=True,unresolved_boxes=boxes,measured_film=True)
        item.update(accepted=True,method=bridge.last_result['method'],checked_states=bridge.last_result['samples'],
                    waypoints=len(proposed))
    except RuntimeError as exc:
        item.update(accepted=False,reason=str(exc))
    results.append(item)
    (out/'withdrawal-replay.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
    clear_route, blocked_goal, crossing = results
    if (not clear_route['accepted'] or blocked_goal['accepted'] or not crossing['accepted']
            or crossing.get('method') not in ('verified_smooth_detour','ompl_replan')):
        raise RuntimeError('Withdrawal replay did not preserve a clear route, a blocked goal, and a validated detour')


if __name__ == '__main__':
    evaluate(*(Path(p) for p in sys.argv[1:]))
