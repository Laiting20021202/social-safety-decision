import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from host import claim_run, require_heartbeat
from motion import ARM_SPEED, FINGER_SPEED, Heartbeat
from trajectory_profile import Profile
import numpy as np
from route import APPROACH, JOINTS, LEFT_FINGER, LEFT_START, LEFT_VIEW, OPEN, PINCH, RIGHT_START, cycle
from viewer import LiveView, marker, Marker
from wire import BUS, checked, decode


class TrialTests(unittest.TestCase):
    def test_one_pinch_and_retraced_approach(self):
        rest = (0.,) * 7
        stages = cycle(rest, rest, .025)
        route = {s.name: s.targets for s in stages}
        self.assertEqual(route['isaac_start'], (LEFT_START + RIGHT_START + (OPEN,),))
        self.assertEqual(route['left_alternate_view'], (LEFT_VIEW + RIGHT_START + (OPEN,),))
        self.assertEqual(tuple(p[7:14] for p in route['right_approach']), APPROACH)
        self.assertEqual(tuple(p[7:14] for p in route['withdraw']), (*reversed(APPROACH[:-1]), RIGHT_START))
        widths = [q[-1] for s in stages for q in s.targets]
        self.assertEqual(widths.count(PINCH), 1)
        self.assertEqual(sum(a>b for a,b in zip(widths,widths[1:])), 1)
        self.assertEqual(stages[-1].targets, (rest + rest + (OPEN,),))
        start = rest + rest + (.025,)
        for stage in stages:
            path = Profile(start, stage.targets, ARM_SPEED, FINGER_SPEED)
            speed = np.abs(path.velocity(np.linspace(0., path.duration, 501)))
            self.assertLessEqual(speed[:,:-1].max(), ARM_SPEED + 1e-10)
            self.assertLessEqual(speed[:,-1].max(), FINGER_SPEED + 1e-10)
            for knot, q in zip(path.knots, (start, *stage.targets)):
                np.testing.assert_allclose(path.sample(knot)[0], q, atol=1e-10)
            np.testing.assert_allclose(path.sample(0)[1:], 0., atol=1e-9)
            np.testing.assert_allclose(path.sample(path.duration)[1:], 0., atol=1e-9)
            start = stage.targets[-1]

    def test_overlap_matches_the_original_curve_through_an_intermediate_knot(self):
        path = Profile((0.,.02), [(0.25,.02),(.55,.02)], .12, .01)
        knot = path.knots[1]
        self.assertGreater(path.sample(knot)[1][0], .01)
        for derivative in (1,2):
            np.testing.assert_allclose(path.sample(knot-1e-7)[derivative],
                                       path.sample(knot+1e-7)[derivative], atol=1e-6)
        from scipy.interpolate import BPoly
        for now in (knot-.23, knot-.13):
            window, covered = path.window(now)
            t = [v[0] for v in window]
            reconstructed = BPoly.from_derivatives(t, [list(v[1:]) for v in window])
            phases = np.linspace(now, covered, 31)
            np.testing.assert_allclose(reconstructed(phases), path.curve(phases), atol=1e-9)
            self.assertLessEqual(t[-1]-now, .641)
            np.testing.assert_allclose(window[-1][2:], 0., atol=1e-9)

    def test_physical_session_is_single_use_even_after_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            claim_run(path)
            with self.assertRaises(FileExistsError):
                claim_run(path)

    def test_disconnected_operator_cannot_start_a_native_launch(self):
        with patch('host.select.select', return_value=([0], [], [])), patch('host.os.read', return_value=b''):
            with self.assertRaisesRegex(RuntimeError, 'closed before native startup'):
                require_heartbeat()

    def test_motor_reply_with_kernel_timestamp_and_motor_identity(self):
        name, (t, q, state) = decode(b'(1796011036.832519) can0 014##5148F887FF9091F1F')
        self.assertEqual(name, 'openarm_right_joint4')
        self.assertEqual((t, state), (1796011036.832519, 1))
        self.assertAlmostEqual(q, 1.5168, places=2)
        self.assertIsNone(decode(b'(1796011036.832519) can0 014##5138F887FF9091F1F'))
        self.assertIsNone(decode(b'(1796011036.832519) can0 004##5148F887FF9091F1F'))

    def test_all_sixteen_must_be_fresh_and_enabled(self):
        rows = {n: (4., 0., 1) for names in BUS.values() for n in names}
        self.assertEqual(len(checked(rows, 4.05, True)), 16)
        for row in [(3., 0., 1), (4., 0., 0), (4.,0., 8)]:
            with self.assertRaises(RuntimeError):
                checked(dict(rows, openarm_left_joint4=row), 4.05, True)

    def test_lost_connection(self):
        with patch('motion.select.select', return_value=([0],[],[])), patch('motion.os.read',return_value=b''):
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                Heartbeat(False).check()

    def test_viewer_drops_expired_wire_data_and_other_sources(self):
        n = Mock()
        n.sample = 10**9, {name:0. for name in (*JOINTS, LEFT_FINGER)}
        n.model.markers.return_value = [marker('encoders', 1, Marker.MESH_RESOURCE)]
        for source, age, expected in [('cod_snack_native_trial', 0., True),
                                      ('cod_snack_native_trial', .8, False), ('planner', 0., False)]:
            n.get_clock.return_value.now.return_value.nanoseconds = int((1.+age)*1e9)
            n.get_publishers_info_by_topic.return_value = [NS(node_name=source,node_namespace='/')]
            LiveView.draw(n)
            self.assertEqual(any(m.ns=='encoders' for m in n.pub.publish.call_args.args[0].markers), expected)
