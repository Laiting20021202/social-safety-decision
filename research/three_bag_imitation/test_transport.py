from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'hardware' / 'retail_grasp'))
from transport_feedback import TransportFeedback, drive_targets
from evaluate_transport import FAULTS, episode, evaluate, simulate_pairs


def test_simulated_recovery_requires_live_contact_and_a_time_bounded_force_loss():
    feedback = TransportFeedback()
    feedback.lift_loads.extend([9.5]*30)
    for tick in range(360):
        load = 9.5 if tick < 50 else 5.5
        assert not feedback.observe(tick/120, .009, .0025, load, True, 1/120)
    assert 0 < feedback.extra_close <= .0023
    held = feedback.extra_close
    lost = [feedback.observe((360+i)/120, .009, .0025, 0, False, 1/120) for i in range(31)]
    assert not any(lost[:25]) and lost[-1] and feedback.extra_close == held


def test_fault_targets_are_independent_of_the_requested_trajectory():
    request = np.zeros(5)
    request[[3,4]] = .0025
    paused = np.array([-.2, .5])
    command = drive_targets(request, [0,1], [3,4], 'combined', 'carry', 5., True, paused, .0005)
    np.testing.assert_allclose(command, [-.2,.5,0.,.00485,.00485])
    np.testing.assert_allclose(request, [0.,0.,0.,.0025,.0025])


def test_a_missed_pick_counts_only_if_a_real_fault_was_observed_before_release():
    data = dict(seed=7, condition='miss', grip_policy='adaptive', passed=False, supply_events=[1],
                disturbances=['missed_pickup'], grip_events=[dict(bag=1,event='pickup_hold')], phases=[])
    assert episode(data)['safe_hold_before_release']
    assert episode({**data, 'row_y_spread_m': .18})['row_y_spread_m'] is None
    assert episode(data)['placement_failures']['row'] == ['incomplete_three_pouches']
    assert not episode({**data,'disturbances':[]})['safe_hold_before_release']
    assert not episode({**data,'phases':[dict(bag=1,phase='open',takeup_per_finger_m=0.)]})['safe_hold_before_release']


def test_previously_seen_seed_cannot_enter_a_new_comparison(tmp_path):
    split = {name: [n] for n, name in enumerate(FAULTS)}
    with pytest.raises(ValueError, match="distinct prospective"):
        evaluate(tmp_path, dict(development=[], earlier_evaluation={'lag': split['lag']},
                                prospective_by_condition=split))


def test_both_policies_replay_identical_scenes_in_separate_outputs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr('evaluate_transport.subprocess.run', lambda command, **kwargs:
                        calls.append((command[1:], kwargs['env']['TRIAL_OUTPUT'], kwargs['check'])))
    simulate_pairs(tmp_path, {'prospective_by_condition': {'compliance': [14, 25]}})
    assert calls == [
        (['--grip-policy', name, '--condition', 'compliance', '--seeds', '14', '25'],
         str(tmp_path / f'{prefix}-compliance'), True)
        for name, prefix in [('reference','paired-reference'), ('adaptive','candidate')]
    ]
