"""Extract geometric knots from the lab's successful Isaac 4.5 cod-snack episode."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TRACE = '9985d8c95e53aa98e87321491dd65e5139221befb901ea3098bbd82d02b693af'


def simplify(q, first, last, tolerance=.004):
    """Bound maximum per-joint deviation from the nearest point on each chord."""
    segment = q[first:last+1]
    chord = q[last] - q[first]
    norm = float(chord @ chord)
    u = np.clip((segment - q[first]) @ chord / norm, 0., 1.) if norm else np.zeros(len(segment))
    errors = np.max(np.abs(segment - (q[first] + u[:, None] * chord)), axis=1)
    mid = first + int(np.argmax(errors))
    if first < mid < last and errors[mid-first] > tolerance:
        return simplify(q, first, mid, tolerance)[:-1] + simplify(q, mid, last, tolerance)
    return [first,last]


def extract(episode):
    trace = episode/'geometry-trace.npz'
    if hashlib.sha256(trace.read_bytes()).hexdigest() != TRACE:
        raise ValueError('trace does not match the validated cod-snack episode')
    result = json.loads((episode/'result.json').read_text())
    if not (result['success'] and result['pouch_touched_shelf'] and result['optical_lift']['confirmed']):
        raise ValueError('source did not demonstrate lift and shelf support')
    with np.load(trace, allow_pickle=False) as d:
        labels = list(d['phase'])
        def last(phase):
            return len(labels)-1-labels[::-1].index(phase)
        names = list(d['joint_names'])
        q = d['joint_positions'][:,[names.index(f'openarm_right_joint{i}') for i in range(1,8)]].astype(float)
        def vec(a):
            return [round(float(x),7) for x in a]
        spans = {'lift': (last('pinch'),last('lift')), 'carry': (last('lift'),labels.index('place')-1),
                 'place':(labels.index('place')-1,last('place')),
                 'withdraw': (last('place'),last('withdraw_1'))}
        return {'episode':episode.name,'trace_sha256':TRACE,'slot_surface':result['slot_surface'],
                'tip_link':'openarm_right_fingertip_center',
                'tip_xyz':{k:vec(d['measured_tip_xyz'][i]) for k,i in
                           [('pickup',last('pinch')),('lift',last('lift')),('seat',last('place')),('clear',last('withdraw_1'))]},
                'segments':{k:[{'sample':i,'q':vec(q[i])} for i in simplify(q,a,b)]
                            for k,(a,b) in spans.items()}}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(extract(a.episode),separators=(',',':'),allow_nan=False)+'\n')
