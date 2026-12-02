"""Estimate loaded shaft response from whole, fixed-command OpenArm trials."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def fit_episode(folder):
    events = [json.loads(line) for line in (folder / 'nuc-events.log').read_text().splitlines()
              if line.startswith('{')]
    pickup = next(e for e in events if e['event'] == 'package_contact')
    end = min([e['time'] for e in events if e['time'] > pickup['time']
               and e['event'] in ('package_grip_takeup', 'package_contact_hold', 'interrupted')]
              or [float('inf')])
    samples = {}
    for line in (folder / 'tracking.jsonl').read_text().splitlines():
        row = json.loads(line)
        finger = row.get('right_finger')
        if finger and pickup['time'] <= finger[0] < end and row['stage'] in ('bag1/grasp', 'bag1/lift', 'bag1/carry_to_shelf'):
            samples[finger[0]] = finger[1:]
    # Use only loaded intervals before any change to the issued closing position.
    bins = {}
    for stamp, (width, shaft) in sorted(samples.items()):
        if .40 <= shaft <= .75:
            bins.setdefault(int((stamp - pickup['time'])*4), []).append((width, shaft))
    values = [np.median(group, axis=0) for group in bins.values()]
    slopes = [(b[1]-a[1])/(b[0]-a[0]) for a,b in combinations(values,2) if abs(b[0]-a[0]) >= .0003]
    if len(slopes) < 8:
        raise ValueError(f'{folder.name} has too few distinct loaded widths')
    slope = float(np.median(slopes))
    return dict(episode=folder.name, loaded_quarter_seconds=len(bins), slope_nm_per_m=slope,
                fixed_finger_command_m=pickup['hold_m'])


def fit(folders):
    if len({p.resolve() for p in folders}) != len(folders) or len(folders) < 2:
        raise ValueError('Provide distinct, fixed-command training runs')
    trials = [fit_episode(folder) for folder in folders]
    slopes = [t['slope_nm_per_m'] for t in trials]
    if not all(50. <= slope <= 250. for slope in slopes):
        raise ValueError('Loaded shaft response is outside the calibrated range')
    return dict(version=1, shaft_nm_per_m=round(float(np.median(slopes)), 4), training=trials)


def replay(folder, stiffness):
    """Score distinct bins at fixed issued widths from a whole excluded trial."""
    events = [json.loads(l) for l in (folder/'nuc-events.log').read_text().splitlines() if l.startswith('{')]
    pickup = next(e for e in events if e['event'] == 'package_contact')
    ok = (pickup['shaft_nm'] >= .50 and pickup['shaft_nm'] - pickup['open_baseline_nm'] >= .50
          and pickup['width_m'] - pickup['hold_m'] >= .0035)
    result = dict(episode=folder.name, pickup_snapshot_meets_load_and_deflection_thresholds=ok)
    if not ok:
        return result
    samples = {}
    for line in (folder/'tracking.jsonl').read_text().splitlines():
        row = json.loads(line)
        finger = row.get('right_finger')
        if finger and row['stage'] in ('bag1/grasp','bag1/lift','bag1/carry_to_shelf'):
            samples[finger[0]] = finger[1:]
    fixed = pickup
    intervals = []
    for event in events:
        if event['event'] == 'package_grip_takeup' and fixed is not None:
            intervals.append((fixed, event['time']))
            fixed = None
        elif event['event'] == 'package_grip_reloaded':
            fixed = event
    if fixed is not None:
        intervals.append((fixed, max(samples)))
    absolute_errors = []
    for reference, end in intervals:
        bins = {}
        for stamp,(width,shaft) in sorted(samples.items()):
            if reference['time'] + .06 <= stamp < end and shaft >= .40:
                estimate = reference['shaft_nm'] + stiffness * (width-reference['width_m'])
                bins.setdefault(int((stamp-reference['time'])*10), []).append(abs(shaft-estimate))
        absolute_errors.extend(np.median(group) for group in bins.values())
    result.update(fixed_command_windows=len(intervals), observations_100ms=len(absolute_errors),
                  median_abs_error_nm=float(np.median(absolute_errors)) if absolute_errors else None,
                  max_abs_error_nm=float(max(absolute_errors)) if absolute_errors else None)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('episodes', type=Path, nargs='+')
    cli.add_argument('--replay', type=Path, nargs='+')
    cli.add_argument('--replay-out', type=Path)
    options = cli.parse_args()
    if bool(options.replay) != bool(options.replay_out):
        cli.error('--replay and --replay-out are required together')
    if options.replay and set(p.resolve() for p in options.replay) & set(p.resolve() for p in options.episodes):
        cli.error('Replay episodes must be excluded from fitting')
    fitted = fit(options.episodes)
    options.out.write_text(json.dumps(fitted, indent=2) + '\n')
    if options.replay:
        rows = [replay(folder, fitted['shaft_nm_per_m']) for folder in options.replay]
        options.replay_out.write_text(json.dumps(rows, indent=2) + '\n')
