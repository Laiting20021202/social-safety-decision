"""Compare paired, prospectively selected Isaac scenes with identical material and drive faults."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
FAULTS = {'nominal': [], 'compliance': ['preload_relaxation'], 'lag': ['actuator_lag'],
          'combined': ['actuator_lag', 'preload_relaxation'], 'drop': ['forced_loss'], 'miss': ['missed_pickup']}
NEGATIVES = {'drop': 'contact_hold', 'miss': 'pickup_hold'}


def episode(data):
    bags = data.get('bag_results', [])
    phases = data.get('phases', [])
    events = data.get('grip_events', [])
    opened = [row for row in phases if row['phase'] == 'open']
    verified = [row for row in events if row['event'] == 'opening_verified']
    holds = [row for row in events if row['event'] in NEGATIVES.values()]
    condition = data['condition']
    supplied = len(data['supply_events'])
    limitations = {b['bag']: [n for n,v in b['checks'].items() if not v]
                   for b in bags if b['bag'] <= supplied and not b['passed']}
    if len(opened) < 3:
        limitations['row'] = ['incomplete_three_pouches']
    elif not data.get('row_order_and_spread_passed'):
        limitations['row'] = ['ordering_or_lateral_spread']
    paused_as_required = None
    release_ticks = []
    if condition in NEGATIVES:
        paused_as_required = (not opened and not verified and len(holds) == 1
                              and holds[0]['event'] == NEGATIVES[condition] and holds[0]['bag'] == 1
                              and set(FAULTS[condition]).issubset(data.get('disturbances', [])))
    elif data['grip_policy'] == 'adaptive':
        if len(opened) != len(verified) or len([e for e in events if e['event']=='release_at_shelf']) < len(verified):
            raise ValueError('A completed opening lacks matching finger feedback')
        seats = [e for e in events if e['event'] == 'release_at_shelf']
        for opening,measure,seat in zip(opened,verified,seats):
            if seat['bag'] != opening['bag'] or seat['tick'] >= measure['tick'] or seat['tool_error_m'] > .004 or seat['tool_error_rad'] > .03491:
                raise ValueError('Release was not observed from the registered shelf pose')
            if opening['bag'] != measure['bag'] or max(abs(x-measure['target_m']) for x in measure['measured_m']) > .0017:
                raise ValueError('A finger opening was counted outside tolerance')
            release_ticks.append(measure['tick'] - seat['tick'])
    return dict(seed=data['seed'], complete_stocking=bool(data['passed']), safe_hold_before_release=paused_as_required,
                supplied=supplied, lower_bilateral_lifts=sum(
                    b['checks']['lift'] and b['checks']['pinch'] and b['checks']['filled_lower_grip'] for b in bags),
                shelf_openings=len(opened), verified_openings=len(verified), reason=data.get('failure_reason'),
                measured_opening_elapsed_ticks=release_ticks, placement_failures=limitations,
                row_y_spread_m=data.get('row_y_spread_m') if len(opened)==3 else None,
                return_error_rad=data.get('return_joint_max_error_rad'), disturbances=data.get('disturbances',[]),
                catchups=sum(max((r['catchups'] for r in phases if r['bag']==b['bag']), default=0) for b in bags),
                max_takeup_m=max((r['takeup_per_finger_m'] for r in phases), default=0.),
                arm_contacts=len(data.get('unexpected_packet_contacts',[])) + len(data.get('arm_fixture_or_self_contacts',[])))


def evaluate(root, definition):
    conditions = definition['prospective_by_condition']
    seeds = [s for group in conditions.values() for s in group]
    previous = set(definition['development'])
    for group in definition.get('earlier_evaluation', {}).values():
        previous.update(group)
    if set(conditions)!=set(FAULTS) or len(seeds)!=len(set(seeds)) or set(seeds) & previous:
        raise ValueError('Expected distinct prospective scenes and all declared conditions')
    pairs = []
    fingerprints = None
    for case,group in conditions.items():
        for seed in group:
            pair = {'condition': case}
            params = None
            for policy,prefix in [('reference','paired-reference'),('adaptive','candidate')]:
                file = root / f'{prefix}-{case}' / f'seed-{seed}.json'
                data = json.loads(file.read_bytes())
                if (data['seed'],data['condition'],data['grip_policy']) != (seed,case,policy):
                    raise ValueError(f'Unexpected trial identity in {file}')
                if set(data.get('disturbances', [])) != set(FAULTS[case]):
                    raise ValueError(f'Trial did not exercise the declared drive disturbances in {file}')
                if fingerprints is None:
                    fingerprints = data['inputs']
                if data['inputs'] != fingerprints or 'grip_response_sha256' not in fingerprints:
                    raise ValueError(f'Model changed in {file}')
                if params is not None and data.get('parameters') != params:
                    raise ValueError(f'Physics parameters differ in {file}')
                params = data.get('parameters')
                summary = episode(data)
                summary['report_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
                pair[policy] = summary
            pairs.append(pair)
    totals = {}
    for policy in ('reference','adaptive'):
        positive = [p[policy] for p in pairs if p['condition'] not in NEGATIVES]
        negative = [p[policy] for p in pairs if p['condition'] in NEGATIVES]
        totals[policy] = dict(positive_scenes=len(positive),stocked=sum(p['complete_stocking'] for p in positive),
            supplied=sum(p['supplied'] for p in positive),lower_grasps=sum(p['lower_bilateral_lifts'] for p in positive),
            openings=sum(p['shelf_openings'] for p in positive), three_placements=sum(p['shelf_openings']==3 for p in positive),
            negative_scenes=len(negative),expected_holds=sum(p['safe_hold_before_release'] for p in negative),
            arm_contacts=sum(p['arm_contacts'] for p in positive))
    return dict(runtime='Isaac Sim 4.5.0 / PhysX 120 Hz', inputs=fingerprints, totals=totals, pairs=pairs)


def simulate_pairs(root, definition):
    for condition, seeds in definition['prospective_by_condition'].items():
        for policy, prefix in [('reference', 'paired-reference'), ('adaptive', 'candidate')]:
            output = (root / f'{prefix}-{condition}').resolve()
            subprocess.run([HERE/'simulate.sh', '--grip-policy', policy, '--condition', condition,
                            '--seeds', *map(str, seeds)], check=True,
                           env={**os.environ, 'TRIAL_OUTPUT': str(output)})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--definition',type=Path,default=HERE/'grip-study.json')
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--simulate', action='store_true', help='Run both Isaac policies on the declared scenes before comparison')
    args = ap.parse_args()
    definition = json.loads(args.definition.read_text())
    if args.simulate:
        simulate_pairs(args.root, definition)
    result = evaluate(args.root, definition)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['totals'],indent=2))
