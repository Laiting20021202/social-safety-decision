"""Export nominal, fixed-fixture references from one successful soft-pouch recording."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from policy import Arm, Policy
from qualify import verify_nominal_grip
from rollout import CENTERED_GRIP, LOWER_GRIP
from shadow import infer


def compact(samples, tolerance=.005):
    """Keep bends of the joint-space curve; time scaling is owned by the native player."""
    values = np.asarray(samples)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))]
    keep = {0, len(values)-1}
    intervals = [(0, len(values)-1)]
    while intervals:
        start, end = intervals.pop()
        if end <= start + 1:
            continue
        chord = values[end] - values[start]
        section = values[start+1:end]
        # Arc length preserves a reversal even when every point is on the same chord.
        fraction = (distance[start+1:end] - distance[start]) / max(distance[end] - distance[start], 1e-15)
        error = abs(section - values[start] - fraction[:, None] * chord).max(axis=1)
        if error.max() > tolerance:
            mid = start + 1 + int(error.argmax())
            keep.add(mid)
            intervals.extend([(start, mid), (mid, end)])
    return values[sorted(keep)].round(7).tolist()


def export(observations, report_path, model_path, release_path, fixture_path, urdf):
    report = json.loads(report_path.read_text())
    verify_nominal_grip(report)
    with gzip.open(observations, 'rt') as stream:
        captures = json.load(stream)
    if not report['passed'] or [x['packet'] for x in captures] != [1, 2, 3]:
        raise ValueError('Need a completed three-packet recording')
    for key, path in [('policy_sha256', model_path), ('release_calibration_sha256', release_path),
                      ('urdf_sha256', urdf), ('fixture_sha256', fixture_path),
                      ('rollout_sha256', Path(__file__).with_name('rollout.py')),
                      ('limits_sha256', Path(__file__).with_name('qualification.json'))]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report['inputs'][key]:
            raise ValueError('Recording fingerprint differs: ' + key)
    policy, arm = Policy(model_path), Arm(urdf)
    release = json.loads(release_path.read_text())
    packets = []
    if len(report['bag_results']) != 3 or len(report['supply_events']) != 3:
        raise ValueError('Recording does not contain three measured transfers')
    for capture, evidence, supply in zip(captures, report['bag_results'], report['supply_events']):
        axes = np.asarray(capture['feed_rotation'])
        if (capture['packet'] != supply['bag'] or not supply['long_edge_on_table'] or
                not np.allclose(capture['feed_center_m'], supply['settled_center_m'], rtol=0, atol=1e-7) or
                not np.allclose(axes[:, 2], supply['settled_long_axis'], rtol=0, atol=1e-7) or
                not np.allclose(axes[:, 0], supply['settled_face_normal'], rtol=0, atol=1e-7)):
            raise ValueError('Source observations and verified report describe different packets')
        if not evidence['checks']['filled_lower_grip']:
            raise ValueError('Both fingers need a measured lower-body contact')
        result = infer(capture, policy, arm, release)
        if result['pending_observation']:
            raise ValueError('Recording is missing a shelf observation')
        segments = []
        frames = {}
        for seg in result['segments']:
            name, qs = seg['phase'], compact(seg['right_q_rad'])
            if name in ('descend', 'press'):
                frames['pickup' if name == 'descend' else 'seat'] = arm.fk(qs[-1]).round(8).tolist()
            segments.append(dict(name=name, q=qs, finger_m=seg['target_finger_m']))
        packets.append(dict(feed_center_m=capture['feed_center_m'], feed_rotation=capture['feed_rotation'],
                            precision=frames, segments=segments))
    return dict(frame='openarm_body_link0', seed=report['seed'], inputs=report['inputs'],
                recorded_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                grasp_offset_packet_m=(CENTERED_GRIP if report.get("motion_policy") in ("centered","seam") else LOWER_GRIP).tolist(), right_start=policy.start_q.tolist(),
                left=policy.left_q[:7].tolist(), fixture=captures[0]['fixture'], packets=packets)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('observations', 'report', 'model', 'release', 'fixture', 'urdf', 'out'):
        cli.add_argument('--'+key, required=True, type=Path)
    a = cli.parse_args()
    obj = export(a.observations, a.report, a.model, a.release, a.fixture, a.urdf)
    a.out.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')
