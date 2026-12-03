import json
from types import SimpleNamespace
import unittest

import numpy as np

from pouch_pose import observed_height, seat_shift
from retail_observer import HandRegion, observe_board
from scene_guard import SceneGuard
from taught import load_route
from trajectory_profile import Profile, FINGER_SPEED, guarded_arm_rate, taught_arm_rate


def message(stamp, **changes):
    frame = dict(frame_id='openarm_body_link0',stamp_ns=stamp,valid=True,hand=False,hand_bounds=None,
                 calibration_sha256='a'*64,last_intrusion_ns=0,last_hand_ns=0,last_unlocated_ns=0,cap_points=[])
    frame.update(changes)
    return SimpleNamespace(data=json.dumps(frame))


class SceneTests(unittest.TestCase):
    def test_fresh_advancing_stereo_after_a_missed_hand_event(self):
        guard=SceneGuard()
        for stamp in [10**9,1_300_000_000,1_700_000_000]:
            guard.receive(message(stamp),stamp)
        self.assertTrue(guard.clear(stamp))
        self.assertFalse(guard.clear(stamp+510_000_000))
        tick=1_800_000_000
        hand=dict(last_intrusion_ns=tick,last_hand_ns=tick,hand_bounds=[[.1,.2,.3],[.2,.3,.4]])
        for dt in [80_000_000,380_000_000,770_000_000]:
            guard.receive(message(tick+dt,**hand),tick+dt)
            self.assertEqual(guard.clear(tick+dt),dt>=730_000_000)
        np.testing.assert_allclose(guard.bounds,hand['hand_bounds'])
        guard.receive(message(tick+dt+1,valid=False),tick+dt+1)
        self.assertFalse(guard.clear(tick+dt+1))

    def test_left_only_hand_is_latched_without_chest_location(self):
        guard=SceneGuard()
        guard.receive(message(10**9,hand=True,last_intrusion_ns=10**9,
                              last_hand_ns=10**9,last_unlocated_ns=10**9),10**9)
        self.assertIsNone(guard.bounds)
        self.assertTrue(guard.unlocated_hand)
        self.assertFalse(guard.clear(10**9))

    def test_occluded_hand_requires_depth_behind_its_previous_position(self):
        region=HandRegion()
        mm=np.full((35,35),800,np.uint16)
        mask=np.zeros_like(mm,dtype=bool);mask[5:22,5:22]=True
        mm[mask]=550
        self.assertTrue(region.update([mask],mm))
        self.assertTrue(region.update([],mm))
        mm[mask]=0
        self.assertTrue(region.update([],mm))
        mm[mask]=800
        self.assertFalse(region.update([],mm))

    def test_rgb_only_detection_remains_held_until_old_background_returns(self):
        region = HandRegion()
        background = np.full((35,35), 800, dtype=np.uint16)
        mask = np.zeros_like(background, dtype=bool)
        mask[5:22,5:22] = True
        self.assertFalse(region.update([], background))
        occluded = background.copy()
        occluded[mask] = 0
        with self.assertRaisesRegex(ValueError, 'occluded'):
            region.update([mask], occluded)
        occluded[mask] = 550
        self.assertTrue(region.update([], occluded))
        self.assertFalse(region.update([], background))

    def test_registration_uses_independent_points(self):
        from camera_registration import fit_registration
        pairs = []
        for x, y in [(0,0), (.12,0), (0,.15), (.13,.13), (.05,.05), (.16,.07), (.05,.17)]:
            pairs.append(dict(camera_m=[x,y,.45], base_m=[x+.12,y-.20,.55]))
        survey = dict(serial='319522065801', frame='camera1_color_optical_frame',
                      parent='openarm_body_link0', fit=pairs[:4], holdout=pairs[4:])
        result = fit_registration(survey)
        np.testing.assert_allclose(np.asarray(result['base_from_camera'])[:3,3], [.12,-.20,.10], atol=1e-8)
        survey['holdout'][0] = pairs[0]
        with self.assertRaisesRegex(ValueError,'distinct'):
            fit_registration(survey)

    def test_backboard_displacement_and_occlusion(self):
        fixture={'board_x_m':.37,'deck_z_m':.13}
        k=np.array([[300.,0.,120.],[0.,300.,85.],[0.,0.,1.]])
        t=np.eye(4);t[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
        t[:3,3]=[-.13,-.13,.34]
        mm=np.full((170,240),500,np.uint16)
        self.assertAlmostEqual(observe_board(mm,k,t,fixture)[2],.37)
        with self.assertRaises(ValueError):
            observe_board(mm+24,k,t,fixture)
        with self.assertRaises(ValueError):
            observe_board(mm*0,k,t,fixture)

    def test_height_uses_long_axis_and_rotates_shift_into_shelf_frame(self):
        route=load_route();p=route['packets'][0]
        u=np.asarray(p['feed_rotation'])[:,2];tip=np.asarray(p['precision']['pickup'])[:3,3]
        pts=tip+(.168-.066)*u+np.linspace(-.01,.01,50)[:,None]*np.asarray(p['feed_rotation'])[:,1]
        h=observed_height(pts,tip,u)
        self.assertAlmostEqual(h,.066)
        shift=seat_shift(p,route['grasp_offset_packet_m'],[h]*3)
        self.assertAlmostEqual(np.linalg.norm(shift),.008,places=5)
        self.assertGreater(shift[0],0);self.assertGreater(shift[2],0)
        for samples in ([],[h,h+.008,h],[.09]*3,[float('nan')]*3):
            with self.assertRaises(ValueError):
                seat_shift(p,route['grasp_offset_packet_m'],samples)

    def test_acceleration_jerk_and_width_limits_during_faster_cruise(self):
        from trajectory_profile import ARM_SPEED,ARM_ACCEL,ARM_JERK,RAMP_RATE_LIMIT,derivative_bound
        speed=guarded_arm_rate('return_wrist')
        self.assertGreater(speed,taught_arm_rate('return_wrist'))
        self.assertEqual(guarded_arm_rate('seat_on_shelf'),taught_arm_rate('seat_on_shelf'))
        path=Profile([0.,0.,.008],[[.3,.18,.008],[.41,.19,.008],[.8,.23,.008]],arm_rate=speed,blend=True)
        for i,b in enumerate((ARM_SPEED*speed,ARM_ACCEL*RAMP_RATE_LIMIT**2,ARM_JERK*RAMP_RATE_LIMIT**3),1):
            self.assertLessEqual(max(derivative_bound(path.curve.derivative(i))[:-1]),b+1e-7)
        np.testing.assert_allclose(path.sample(path.duration)[1:],0.,atol=1e-10)
        self.assertLessEqual(derivative_bound(path.velocity)[-1],FINGER_SPEED)

    def test_fast_empty_turn_needs_deck_and_backboard_clearance(self):
        from taught import adaptive_stage_rate, free_wrist_turns
        def tip(q):
            pose = np.eye(4)
            pose[:3,3] = q[:3]
            return pose
        fixture = {'deck_z_m':.12, 'board_x_m':.37}
        stages = [SimpleNamespace(name='face_shelf',packet=i,
                    targets=[[.20,0.,.29],end]) for i,end in enumerate(
                    [[.22,.02,.28],[.21,.01,.16],[.34,0.,.30]],1)]
        clear = free_wrist_turns(stages,fixture,tip)
        self.assertEqual(clear,{1})
        contact = taught_arm_rate('face_shelf')
        self.assertGreater(adaptive_stage_rate('face_shelf',1,False,clear),contact)
        self.assertEqual(adaptive_stage_rate('face_shelf',1,True,clear),contact)
        self.assertEqual(adaptive_stage_rate('face_shelf',2,False,clear),contact)

    def test_relative_seal_rotation_adjusts_loaded_carry_only(self):
        from pouch_pose import lift_slip
        from scipy.spatial.transform import Rotation
        seal = np.array([0.,0.,.10])
        self.assertEqual(lift_slip(seal,seal)[2],1.)
        after = Rotation.from_euler('x',12,degrees=True).apply(seal)
        angle,shift,rate = lift_slip(seal,after)
        self.assertAlmostEqual(angle,12.)
        self.assertLess(shift,1e-10)
        self.assertLess(rate,1.)
        guard=SceneGuard()
        for box in (Rotation.from_euler('x',26,degrees=True).apply(seal),seal*1.2):
            with self.assertRaises(ValueError):
                lift_slip(seal,box)
        with self.assertRaises(ValueError):
            guard.seal_in_gripper(np.eye(4),10**9,raised=True)

    def test_seal_is_associated_separately_at_pickup_and_after_lift(self):
        from retail_observer import cap_surfaces
        packet = load_route()['packets'][0]
        center = np.asarray(packet['feed_center_m']) + .072*np.asarray(packet['feed_rotation'])[:,2]
        k = np.array([[300.,0.,160.],[0.,300.,120.],[0.,0.,1.]])
        base = np.eye(4)
        base[:3,:3] = [[0,0,1],[-1,0,0],[0,-1,0]]
        base[:3,3] = center - [.5,0.,0.]
        image = np.zeros((240,320,3),np.uint8)
        depth = np.full(image.shape[:2],500,np.uint16)
        image[105:136,156:164,2] = 220
        low,high = cap_surfaces(image,depth,k,base,packet)
        self.assertGreater(len(low),22)
        self.assertEqual(high,[])
        image[33:64,156:164,2] = 220
        low,high = cap_surfaces(image,depth,k,base,packet)
        diff = np.median(high,axis=0) - np.median(low,axis=0)
        np.testing.assert_allclose(diff,[0.,0.,.12],atol=.001)

    def test_temporary_seal_occlusion_resumes_at_a_stationary_grip(self):
        from unittest.mock import patch
        from motion import Player
        from pouch_pose import ObservationPending
        clock=[0.]
        node=SimpleNamespace(base_from_world=np.eye(4),tip=lambda q:np.eye(4),stage='bag1/lift')
        node.pump=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
        fake=SimpleNamespace(node=node,monitor=lambda:([0.]*15,[0.]*15))
        def observe(tip,stamp):
            if clock[0] < 4.:
                raise ObservationPending('red seal occluded')
            return 'measured'
        with patch('motion.time.monotonic',side_effect=lambda:clock[0]),patch('motion.report') as notice:
            self.assertEqual(Player.read_stationary_seal(fake,observe),'measured')
            self.assertTrue(notice.called)
