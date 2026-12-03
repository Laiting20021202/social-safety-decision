"""Rescore an archived visual stocking run from its physical report and continuous bag poses."""
import argparse
import hashlib
import json
from pathlib import Path

from shelf_stability import audit_trace, contact_outcome


def regrade(report_path, trace_path, fixture_path):
    report = json.loads(report_path.read_bytes())
    fixture = json.loads(fixture_path.read_bytes())
    limits = json.loads(Path(__file__).with_name('qualification.json').read_text())['success']
    expected = 'seed-' + str(report['seed']) + '-trace.json'
    if trace_path.name != expected or trace_path.parent.resolve() != report_path.parent.resolve():
        raise ValueError('Choose the report and its trace from the same trial directory')
    if not report.get('visual_servo'):
        raise ValueError('Expected a post-grasp visual trial')
    trace = json.loads(trace_path.read_bytes())
    monitor = audit_trace(trace,fixture)
    result = contact_outcome(report,monitor,fixture.get('row_y_m',-.135),limits)
    return dict(seed=report['seed'], original_passed=report['passed'], source='archived Isaac physics trace',
                trace_samples=len(trace), physics_hz=120,
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (report_path,trace_path,fixture_path)},
                **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--fixture',type=Path,default=Path(__file__).resolve().parents[2]/'results/three_bag_imitation/fixture.json')
    args = parser.parse_args()
    print(json.dumps(regrade(args.report,args.trace,args.fixture),indent=2))
