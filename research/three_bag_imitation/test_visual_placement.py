"""Regression checks for camera-derived placement and path-specific hand clearance."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from stocking_watch import Watch
from visible_hand_space import HandSpace
from visual_pouch import FilmObserver, PouchPose, UnseenPouch, fit_rigid, full_welds, photo_surface, pose_error, unproject


class VisualPlacement(unittest.TestCase):
    def test_depth_reconstructs_rotated_print_in_base_metres(self):
        points = photo_surface(np.array([[.25,.17],[.64,.19],[.72,.80],[.37,.86],[.47,.46]]))
        true = PouchPose(np.array([.22,-.15,.32]),Rotation.from_euler('zy',[13,9],degrees=True).as_matrix())
        camera = np.eye(4)
        camera[:3,3] = [.1,-.3,-.42]
        camera[:3,:3] = Rotation.from_euler('x',-17,degrees=True).as_matrix()
        k = np.array([[490.,0,320],[0,480.,180],[0,0,1]])
        optical = (points@true.rotation.T+true.center-camera[:3,3])@camera[:3,:3]
        pixels = optical@k.T
        xyz = unproject(pixels[:,:2]/pixels[:,2:],optical[:,2],k,camera)
        distance,angle = pose_error(fit_rigid(points,xyz),true)
        self.assertLess(distance,1e-8)
        self.assertLess(angle,1e-5)

    def test_cloud_and_encoder_alone_cannot_confirm_release(self):
        prior = PouchPose(np.array([0.,0.,.65]),np.eye(3))
        cameras = {}
        for side in ('chest','left'):
            cameras[side+'_rgb'] = np.zeros((80,100,3),np.uint8)
            cameras[side+'_depth_m'] = np.zeros((80,100))
            cameras[side+'_K'] = np.array([[80.,0,50],[0,80.,40],[0,0,1.]])
            cameras['base_from_'+side] = np.eye(4)
        with self.assertRaises(UnseenPouch):
            FilmObserver().measure(cameras,prior,prior.boundary())

    def test_temporal_weld_width_requires_continuous_contact_and_expires(self):
        from visual_pouch import HeldWelds
        history = HeldWelds()
        case = dict(method='reverse_rgbd',samples=400,span_m=[.011,.115,.150],
                    side_weld_spans_m=[.084,.13],prior_angle_deg=1.,prior_shift_mm=.8)
        history.observe(1.,case,.011,8.)
        self.assertFalse(history.available(1.1,.011,8.,1.))
        history.observe(2.4,case,.0112,8.1)
        import json
        retained = history.available(3.8,np.float32(.0113),np.float32(8.),1.5)
        self.assertEqual(json.dumps({'retained_side_width': retained}),'{"retained_side_width": true}')
        for stamp,jaw,force,streak in [(4.1,.0112,8.,2.), (3.,.013,8.,.8), (3.,.0112,4.,.8), (3.,.0112,8.,.1)]:
            self.assertFalse(history.available(stamp,jaw,force,streak))
        history.observe(3.,dict(case,prior_shift_mm=14.),.0112,8.)
        self.assertFalse(history.available(3.2,.0112,8.,2.))

    def test_lateral_precision_requires_both_observed_side_welds(self):
        from visual_pouch import lateral_welds
        case = dict(method='reverse_rgbd', samples=3600, span_m=[.013,.115,.145],
                    side_weld_spans_m=[.082,.090], prior_angle_deg=3.)
        self.assertTrue(lateral_welds(case))
        self.assertFalse(lateral_welds(dict(case,side_weld_spans_m=[.08,.026])))
        self.assertFalse(lateral_welds(dict(case,span_m=[.012,.097,.141])))
        self.assertFalse(lateral_welds(dict(case,prior_angle_deg=22.)))

    def test_carried_film_encloses_metric_pose_error_at_the_thin_weld(self):
        from pouch_envelope import measured_sections, padded_sections
        directions = np.linspace(0,2*np.pi,721)
        for size,r in (([.026,.136,.186],.009),([.026,.130,.186],.006),([.036,.128,.170],.009)):
            half = np.array(size)/2
            sections = np.array(list(padded_sections(size,r)))/2
            for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
                xy = [sx*(half[0]-r),sy*(half[1]-r)] + r*np.c_[np.cos(directions),np.sin(directions)]
                points = np.c_[xy, np.full(len(xy),half[2])]
                self.assertTrue((abs(points[:,None,:])<=sections[None]+1e-12).all(2).any(1).all())
        # Measured location of the collision against the old solid rectangular corner.
        old_corner = np.array([.01088,-.06793,.04664])
        self.assertFalse((abs(old_corner)<=np.array(list(measured_sections(False)))/2).all(1).any())

    def test_release_predicts_clearance_for_both_sides_of_the_shelf(self):
        from visual_release import jaw_hulls, release_width
        tip = np.eye(4)
        for normal in (np.array([0.,1.,0.]),np.array([0.,-1.,0.])):
            front = .067
            opening = release_width(tip, normal, front)
            self.assertGreaterEqual(opening,.019)
            self.assertLess(opening,.040)
            for width in np.linspace(0.,opening,10):
                for sign,vertices in zip((1,-1),jaw_hulls()):
                    moved = vertices+[0.,sign*width,0.]
                    self.assertLessEqual(np.max(moved@normal),front-.006+1e-12)
            with self.assertRaisesRegex(ValueError,'clearance'):
                release_width(tip,normal,.041)

    def test_yaw_correction_selects_the_protruding_side_of_the_bag(self):
        from visual_release import facing_press
        center = np.array([.31,-.135,.21])
        normal = np.array([1.,0.,0.])
        for yaw in (13,-13):
            film = Rotation.from_euler('z',yaw,degrees=True).as_matrix()
            far,goal,width = facing_press(center,film,normal,.36,.127,np.eye(3))
            self.assertEqual(np.sign(goal[1]-center[1]),np.sign(yaw))
            np.testing.assert_allclose(goal-far,[.06,0.,0.])
            self.assertLess(width,.02)
        self.assertIsNone(facing_press(center,np.eye(3),normal,.36,.127,np.eye(3)))
        self.assertIsNone(facing_press(center,film,normal,.28,.127,np.eye(3)))

    def test_only_resolved_metric_welds_get_the_refined_payload(self):
        good = dict(method='reverse_rgbd',samples=600,span_m=[.01,.115,.165])
        self.assertTrue(full_welds(good))
        self.assertFalse(full_welds(dict(good,span_m=[.01,.103,.165])))
        self.assertFalse(full_welds(dict(good,method='seal_rgbd')))

    def test_free_bag_requires_clear_print_and_a_distinct_supported_pose(self):
        from visual_pouch import ReleasedSupport
        surface = ReleasedSupport(.127, np.array([1.,0.,0.]),.34)
        good = PouchPose(np.array([.31,-.135,.211]),np.eye(3))
        observed = dict(method='print_rgbd',samples=60,rms_mm=1.6)
        self.assertTrue(surface.matches(good,observed))
        for bad in (PouchPose(np.array([.34,-.135,.211]),np.eye(3)),
                    PouchPose(np.array([.31,-.135,.25]),np.eye(3)),
                    PouchPose(good.center, Rotation.from_euler('y',70,degrees=True).as_matrix())):
            self.assertFalse(surface.matches(bad,observed))
        self.assertFalse(surface.matches(good,dict(observed,method='seal_rgbd')))
        self.assertFalse(surface.matches(good,dict(observed,samples=8)))

    def test_partial_blank_back_does_not_update_an_apparent_large_slip(self):
        from visual_pouch import carry_update_consistent
        observed = dict(method='reverse_rgbd', samples=900, span_m=[.01,.115,.165],
                        cloud_support=0, prior_shift_mm=42., prior_angle_deg=8.)
        self.assertFalse(carry_update_consistent(observed))
        self.assertTrue(carry_update_consistent(dict(observed,cloud_support=15)))
        self.assertFalse(carry_update_consistent(dict(observed,cloud_support=15,span_m=[.01,.11,.148])))
        self.assertTrue(carry_update_consistent(dict(observed,prior_shift_mm=5.)))

    def test_residual_boxes_cover_exactly_every_observed_cell(self):
        cloud = HandSpace()
        rng = np.random.default_rng(42)
        cloud.occupied[rng.choice(len(cloud.points),120,replace=False)]=True
        cloud.occupied[:35]=True
        cover = np.zeros(len(cloud.points),bool)
        for lo,hi in np.asarray(cloud.obstacle_boxes()):
            cover |= ((cloud.points>=lo)&(cloud.points<=hi)).all(1)
        np.testing.assert_array_equal(cover,cloud.occupied)

    def test_stale_or_new_hand_invalidates_only_checked_carry_permission(self):
        with tempfile.TemporaryDirectory() as root:
            w = Watch(root,120,allow_residual_plan=True)
            base = dict(blocked=True,unlocated=False,bounds=[[0.,0.,0.],[.02,.02,.02]],
                        visible_rays=125,total_rays=125,causes=['hand_volume_not_yet_clear'],
                        residual_boxes=[[[0.,0.,0.],[.012,.012,.012]]])
            with patch.object(w,'frame_result',return_value=base):
                for t in range(0,91,15):
                    self.assertFalse(w.poll(t,'carry',None))
                self.assertTrue(w.can_plan_around_unknown())
                self.assertFalse(w.checked_carry('carry'))
                w.checked_boxes=frozenset(w.residual_boxes)
                self.assertTrue(w.checked_carry('carry'))
                self.assertFalse(w.checked_carry('seat'))
            with patch.object(w,'frame_result',return_value=dict(base,causes=['left_hand'])):
                self.assertFalse(w.poll(105,'carry',None))
                self.assertFalse(w.checked_carry('carry'))
            with patch.object(w,'frame_result',side_effect=ValueError('stale pair')):
                self.assertFalse(w.poll(150,'carry',None))
                self.assertFalse(w.can_plan_around_unknown())


if __name__ == '__main__':
    unittest.main()
