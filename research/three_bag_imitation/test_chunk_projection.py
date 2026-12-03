"""Offline checks on the timing, trust radius, endpoints and units of a proposal."""
import unittest

import numpy as np

from multimodal_policy import PERIOD
from policy import smooth
from study_control import chunk_progress, project_chunk


class ChunkProjection(unittest.TestCase):
    def setUp(self):
        self.path = np.stack([np.zeros(7), np.ones(7)*.2, np.ones(7)*.9])
        self.q = np.zeros(8)
        self.limits = -np.ones(7), np.ones(7)

    def test_predictions_on_time_registered_path_need_no_correction(self):
        duration = 1.5
        times = PERIOD*np.arange(1, 9)
        proposal = np.zeros((8, 8))
        proposal[:, :7] = (.9*smooth(times/duration))[:, None]
        proposal[:, -1] = 100  # Metres for the finger are excluded from arm planning.
        out, applied, _, used = project_chunk(self.path, self.q, proposal, duration, *self.limits)
        np.testing.assert_allclose(applied, 0., atol=1e-12)
        np.testing.assert_allclose(used, times)
        np.testing.assert_array_equal(out[[0,-1]], self.path[[0,-1]])

    def test_through_clock_preserves_forecast_timing_and_boundary_rates(self):
        t = np.linspace(0., 1., 10001)
        for clock, start_rate, end_rate in (("enter",0.,1.),("cruise",1.,1.),("exit",1.,0.)):
            position = chunk_progress(t,clock)
            slopes = np.diff(position)/np.diff(t)
            self.assertGreaterEqual(min(slopes),-1e-9)
            np.testing.assert_array_equal(position[[0,-1]],[0.,1.])
            np.testing.assert_allclose(slopes[[0,-1]],[start_rate,end_rate],atol=1e-5)
            proposal = np.zeros((8,8))
            proposal[:,:7] = (.9*chunk_progress(PERIOD*np.arange(1,9)/1.5,clock))[:,None]
            _, applied, _, _ = project_chunk(self.path,self.q,proposal,1.5,*self.limits,clock=clock)
            np.testing.assert_allclose(applied,0.,atol=1e-12)

    def test_time_endpoints_and_direction_preserved_under_saturation(self):
        p = np.zeros((8, 8))
        p[:, :7] = np.arange(1,8) * .4
        out, apply, scales, times = project_chunk(self.path, self.q, p, .65, *self.limits)
        self.assertEqual(len(times), 6)
        self.assertTrue(np.all(scales < 1))
        for delta, t in zip(apply, times):
            base = .9*smooth(t/.65)
            direction = p[0, :7] - base
            np.testing.assert_allclose(delta/np.linalg.norm(delta), direction/np.linalg.norm(direction))
        self.assertLessEqual(float(np.linalg.norm(apply, axis=1).max()), .04000001)
        np.testing.assert_array_equal(out[[0,-1]], self.path[[0,-1]])
        unchanged, apply, _, _ = project_chunk(self.path, self.q, p, .07, *self.limits)
        np.testing.assert_array_equal(unchanged, self.path)
        self.assertFalse(apply.size)

    def test_tight_limits_and_stationary_plans(self):
        path = self.path.copy()
        path[1, 1] = .999
        out, _, _, _ = project_chunk(path, self.q, np.ones((8,8))*9., 1.5, *self.limits)
        self.assertLessEqual(float(out.max()), 1.)
        self.assertTrue(np.isfinite(out).all())
        same, app, _, _ = project_chunk(np.zeros((3,7)), self.q, np.ones((8,8)), 1., *self.limits)
        np.testing.assert_array_equal(same, 0.)
        self.assertFalse(app.size)


if __name__ == "__main__":
    unittest.main()
