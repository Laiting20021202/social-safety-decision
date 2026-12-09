"""Replay held, stale, obstructed and withdrawn-hand cases through the live planning server."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from stocking_planner import MoveItSession
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'hardware/retail_grasp'))
from scene_guard import SceneGuard
from kinematics import Model


def main(channel, reference, out):
    data = json.loads(reference.read_text())
    bag = data['packets'][0]
    carried = next(s['q'] for s in bag['segments'] if s['name'] == 'carry')
    start, *knots = np.asarray(carried[3:13])
    pose = np.eye(4)
    pose[:3,:3], pose[:3,3] = bag['feed_rotation'], bag['feed_center_m']
    payload = np.linalg.inv(bag['precision']['pickup']) @ pose
    bridge = MoveItSession(channel)
    # Intruder previously obstructed the demonstrated route at this location.
    hand = [[.20633,-.23866,.17223],[.22633,-.21866,.20623]]
    guard = SceneGuard()
    first = 1_000_000_000
    last = 0
    def observe(tick, active, located=True):
        nonlocal last
        stamp = first+tick*1_000_000
        if active:
            last = stamp
        guard.receive(SimpleNamespace(data=json.dumps(dict(stamp_ns=stamp,valid=True,hand=active,
            frame_id='openarm_body_link0',calibration_sha256='0'*64, last_intrusion_ns=last,
            last_hand_ns=last, last_unlocated_ns=0 if located else last,hand_bounds=hand if located else None))),stamp)
        return guard.clear(stamp) and not guard.unlocated_hand
    def trial(clear, bounds=None):
        try:
            bridge.plan(start,knots,data['left'],.008,1,payload,clear=bool(clear),last_hand_bounds=bounds)
            return {k:v for k,v in bridge.last_result.items() if k!='path'}
        except RuntimeError as exc:
            return dict(accepted=False, reason=str(exc))
    for t in range(0,801,100):
        clear = observe(t,False)
    result = dict(clear=trial(clear))
    result['entry'] = trial(observe(900,True),hand)
    result['early_withdrawal'] = trial(observe(1000,False),hand)
    for t in range(1100,1801,100):
        clear = observe(t,False)
    result['replanned'] = trial(clear,guard.bounds)
    result['stale'] = trial(guard.clear(first+2_500_000_000))
    result['blocked'] = trial(clear,[[-1.,-1.,-.4],[1.,1.,1.]])
    joints = {f'openarm_{side}_joint{i}':value for side, values in [('left',data['left']),('right',start)]
              for i,value in enumerate(values,1)}
    joints.update(openarm_left_finger_joint1=.023,openarm_right_finger_joint1=.008)
    left_palm = Model(Path(os.environ['DEMO_URDF']).read_text()).frames(joints)['openarm_left_hand'][:3,3]
    result['stationary_left'] = trial(clear,[left_palm-.015,left_palm+.015])
    result['unlocated'] = trial(observe(1900,True,located=False))
    for t in range(2000,2801,100):
        clear = observe(t,False)
    result['unlocated_withdrawn'] = trial(clear)
    (out/'planner-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return (result['clear']['accepted'] and result['replanned'].get('method')=='ompl_replan'
            and 'obstructed stationary arm' in result['stationary_left'].get('reason','')
            and all(not result[k]['accepted'] for k in
                    ('entry','early_withdrawal','stale','blocked','unlocated','unlocated_withdrawn')))


if __name__ == '__main__':
    sys.exit(0 if main(*(Path(a) for a in sys.argv[1:])) else 1)
