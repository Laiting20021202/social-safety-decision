import copy
import json
from pathlib import Path
import unittest

import numpy as np

from rollout import Target, observed_slot
from shelf_stability import StandingAudit, contact_outcome, previous_contact, supported_shelf_pose, supporting_pouch
from visual_release import release_width


FIXTURE = dict(board_x_m=.368, deck_z_m=.127)
LIMITS = json.loads(Path(__file__).with_name('qualification.json').read_text())['success']
FINGER = '/World/OpenArm/root_joint/openarm_right_left_finger'
BRUSH = (3, 'open', FINGER+'|/World/Pouch2/Band3')


def pose(x=.32, y=-.135, z=.21, tilt=0):
    half = np.deg2rad(tilt)/2
    return [x, y, z, np.cos(half), 0., np.sin(half), 0.]


def finished():
    centers = [[.35, -.136, .21], [.33, -.133, .21], [.31, -.135, .21]]
    return dict(
        previous_pouch_contacts=[BRUSH], unexpected_packet_contacts=[], row_order_and_spread_passed=True,
        bag_results=[dict(bag=i, center_m=p.copy(), passed=True, checks=dict.fromkeys(
            ('lift','pinch','filled_lower_grip','bottom','deck_load','rear_load','stable','facing','row_y','lean','side_tilt'), True))
            for i,p in enumerate(centers,1)],
        visual_observations=[dict(usable=True, phase='row_inspection', bag=i, center_m=p.copy(),
                                  rotation=np.eye(3).tolist()) for i,p in enumerate(centers,1)],
        grip_events=[dict(event='opening_verified', bag=i) for i in (1,2,3)],
        supply_events=[dict(long_edge_on_table=True) for _ in centers], return_joint_max_error_rad=.001)


class ShelfStabilityTests(unittest.TestCase):
    def test_classifies_only_robot_touches_to_an_earlier_bag(self):
        self.assertEqual(previous_contact(3, BRUSH[2]), 2)
        for pair in (FINGER+'|/World/Pouch3/Band0', FINGER+'|/World/Pouch4/Band0', FINGER+'|/World/Pouch/Band0',
                     '/World/VisitorHand|/World/Pouch1/Band0', '/World/Pouch1/Band0|/World/Pouch2/Band0', FINGER+'|/World/BackPanel'):
            self.assertIsNone(previous_contact(3, pair))

    def test_a_carried_packet_may_lean_on_a_previously_placed_one(self):
        pair = '/World/Pouch2/Band4|/World/Pouch3/Band5'
        self.assertEqual(supporting_pouch(3,pair),2)
        self.assertIsNone(supporting_pouch(1,pair))
        self.assertIsNone(supporting_pouch(3,'/World/Pouch1/Band2|/World/Pouch2/Band0'))
        trial = finished()
        trial['previous_pouch_contacts'] = []
        trial['phases'] = [dict(bag=3, phase='open', contacts={pair:45})]
        trial['bag_results'][1]['passed'] = False
        trial['bag_results'][1]['checks']['side_tilt'] = False
        monitor = StandingAudit(FIXTURE)
        for tick in range(4,128,4):
            monitor.sample(tick,2,[pose(),pose(tilt=18)])
        result = contact_outcome(trial,monitor,-.135,LIMITS)
        self.assertTrue(result['task_completed'])
        self.assertFalse(result['display_quality_passed'])
        self.assertEqual(result['shelved_bag_support_contacts'],[(3,'open',2)])

    def test_brief_rocking_recovers_and_sustained_tipping_latches(self):
        monitor = StandingAudit(FIXTURE)
        for tick in range(4,32,4):
            self.assertFalse(monitor.sample(tick,1,[pose(tilt=68)]))
        self.assertFalse(monitor.sample(32,1,[pose(tilt=8)]))
        for tick in range(36,76,4):
            monitor.sample(tick,1,[pose(tilt=82)])
        self.assertIn(1,monitor.sample(76,1,[pose(tilt=4)]))
        self.assertEqual(monitor.report()['falls'][1]['from_tick'],36)

    def test_support_edge_low_height_and_sampling_gaps(self):
        for bad,reason in [(pose(x=.10),'left shelf footprint'),(pose(z=.148),'lying down or tipping over')]:
            monitor = StandingAudit(FIXTURE)
            monitor.sample(4,1,[bad])
            self.assertFalse(monitor.sample(120,1,[bad]))
            self.assertEqual(monitor.gaps[1],1)
            for tick in range(124,160,4):
                monitor.sample(tick,1,[bad])
            self.assertEqual(monitor.fell[1]['reason'],reason)
            with self.assertRaisesRegex(ValueError,'advancing'):
                monitor.sample(156,1,[bad])
            with self.assertRaisesRegex(ValueError,'Invalid'):
                monitor.sample(160,1,[[0,0,0,0,0,0,0]])

    def test_brushed_bag_can_shift_after_straight_placement(self):
        monitor = StandingAudit(FIXTURE)
        for tick in range(4,124,4):
            monitor.sample(tick,2,[pose(),pose(y=-.10,tilt=19)])
        trial = finished()
        bag = trial['bag_results'][1]
        bag['passed'] = False
        bag['center_m'][1] = -.10
        bag['checks']['row_y'] = False
        trial['row_order_and_spread_passed'] = False
        score = contact_outcome(trial,monitor,-.135,LIMITS)
        self.assertTrue(score['task_completed'])
        self.assertFalse(score['display_quality_passed'])
        for changed in ('not_touched','poor_placement','no_support','no_release','no_return','visitor','arm','interrupted'):
            bad = copy.deepcopy(trial)
            if changed == 'not_touched': bad['previous_pouch_contacts'] = []
            if changed == 'poor_placement': bad['visual_observations'][1]['center_m'][1] = -.35
            if changed == 'no_support': bad['bag_results'][1]['checks']['deck_load'] = False
            if changed == 'no_release': bad['grip_events'].pop()
            if changed == 'no_return': bad.pop('return_joint_max_error_rad')
            if changed == 'visitor': bad['visitor_contacts'] = ['visitor contact']
            if changed == 'arm': bad['arm_fixture_or_self_contacts'] = ['back panel']
            if changed == 'interrupted': bad['failure_reason'] = 'active human'
            self.assertFalse(contact_outcome(bad,monitor,-.135,LIMITS)['task_completed'],changed)
        self.assertFalse(contact_outcome(trial,StandingAudit(FIXTURE),-.135,LIMITS)['task_completed'])
        for tick in range(124,164,4):
            monitor.sample(tick,2,[pose(),pose(tilt=85)])
        self.assertFalse(contact_outcome(trial,monitor,-.135,LIMITS)['task_completed'])

    def test_next_bag_can_enter_with_earlier_upright_but_skewed_pouch(self):
        from scipy.spatial.transform import Rotation
        rotation = Rotation.from_euler('zy',[-8.2,33.4],degrees=True).as_matrix()
        center = [.309,-.102,.195]
        self.assertTrue(supported_shelf_pose(center,rotation,.127,.368,-.135))
        self.assertFalse(supported_shelf_pose([.309,-.102,.31],rotation,.127,.368,-.135))
        self.assertFalse(supported_shelf_pose(center,Rotation.from_euler('y',83,degrees=True).as_matrix(),.127,.368,-.135))

    def test_interrupted_trial_has_no_final_row_grade(self):
        trial = finished()
        trial['grip_events'].pop()
        trial['failure_reason'] = 'held before final release'
        score = contact_outcome(trial,StandingAudit(FIXTURE),-.135,LIMITS)
        self.assertFalse(score['task_completed'])
        self.assertIsNone(score['display_quality_passed'])

    def test_compliant_unload_never_overrides_the_hard_back_panel(self):
        normal = np.array([0.,1.,0.])
        tip = np.eye(4)
        self.assertAlmostEqual(.019,release_width(tip,normal,.040,compliant_previous=True))
        with self.assertRaisesRegex(ValueError,'clearance'):
            release_width(tip,normal,.040)

    def test_third_slot_uses_observed_soft_support_landing_drift(self):
        slot = Target(np.array([.31,-.135,.21]),np.eye(3))
        centered = [np.array([.35,-.135,.21]),np.array([.33,-.135,.21])]
        measured = observed_slot(slot,centered,visual=True)
        shifted = [centered[0],centered[1]+[0.,.012,0.]]
        self.assertLess(observed_slot(slot,shifted,visual=True).centre[1],measured.centre[1])
        self.assertGreater(observed_slot(slot,shifted).centre[1],measured.centre[1])


if __name__ == '__main__':
    unittest.main()
