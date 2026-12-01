import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import BPoly

from motion import Player, TrackingLag
from tracking import ARM_TOL, MAX_LEAD
from route import JOINTS


class TestClock:
    def __init__(self):
        self.t = 0.

    def now(self):
        return NS(nanoseconds=round(self.t * 1e9))


class Plant:
    """Virtual clock, measured encoder, two native JTC quintics and a fixed load offset."""
    def __init__(self, initial, lag):
        self.q = np.array(initial, dtype=float)
        self.lag = np.array(lag, dtype=float)
        self.source = self.q + self.lag
        self.v = self.q * 0.
        self.reference = {}
        self.frozen = False
        self.mock = True
        self.clock = TestClock()
        self.next_stamp = 1
        self.limits = [(-3., 3.)]*14 + [(0., .044)]
        self.bus = Mock()
        self.stage = 'fold_and_raise'

    def get_clock(self):
        return self.clock

    def ready(self, held=True):
        pass

    def state(self):
        return self.next_stamp, tuple(self.q), tuple(self.v)

    def create_publisher(self, kind, topic, depth):
        def publish(msg):
            if hasattr(msg, 'data'):
                self.source[-1] = msg.data[0]
                return
            idx = JOINTS.index(msg.joint_names[0])
            base = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            ts = [base + p.time_from_start.sec + p.time_from_start.nanosec*1e-9 for p in msg.points]
            self.reference[idx] = BPoly.from_derivatives(ts, [[p.positions, p.velocities, p.accelerations] for p in msg.points])
        return NS(publish=publish)

    def pump(self, dt):
        self.clock.t += dt
        self.next_stamp += 1
        for i, curve in self.reference.items():
            self.source[i:i+7] = curve(np.clip(self.clock.t, curve.x[0], curve.x[-1]))
        delta = np.zeros_like(self.q) if self.frozen else (self.source - self.lag - self.q) * min(1., 10.*dt)
        self.q += delta
        self.v = delta/max(dt, .001)


class NativeTrackingTests(unittest.TestCase):
    def test_recorded_residuals_converge_with_a_responsive_actuator(self):
        examples = json.loads(Path(__file__).with_name('tracking-examples.json').read_text())
        for record in examples:
            want = np.r_[record['desired_rad'], .012]
            command = np.r_[record['last_command_rad'], .012]
            measured = np.r_[record['last_encoder_rad'], .012]
            self.assertAlmostEqual(max(abs(measured-want)), .0531, places=3)
            plant = Plant(measured, command-measured)
            # Use deployment time scaling on the virtual clock, without a real operator pipe.
            plant.mock = False
            with patch('motion.Heartbeat'), patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
                player = Player(plant, tuple(command))
                player.trim = (command - want).tolist()
                q = player.settled(tuple(want))
                self.assertLessEqual(max(abs(q-want)), ARM_TOL)
                self.assertGreaterEqual(sum(c.args[0]=='endpoint_trim' for c in log.call_args_list), 2)
                self.assertLessEqual(max(abs(plant.source-plant.q)), MAX_LEAD)
                self.assertEqual(player.trim[-1], 0.)

    def test_stalled_encoder_and_stale_feedback_hold_the_current_stage(self):
        want = np.r_[np.zeros(14), .012]
        measured = want.copy()
        measured[3] -= .079
        plant = Plant(measured, want-measured)
        plant.frozen = True
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(want))
            with self.assertRaisesRegex(TrackingLag, 'did not converge'):
                player.settled(tuple(want))
            self.assertEqual(sum(c.args[0]=='endpoint_trim' for c in log.call_args_list), 1)
            self.assertLessEqual(plant.source[3]-plant.q[3], MAX_LEAD + 1e-8)
            plant.state = lambda: (0, tuple(measured), tuple(measured*0.))
            with self.assertRaisesRegex(RuntimeError, 'encoder sequence stopped'):
                player.wait(.4)

    def test_transient_lag_resumes_at_next_unvisited_knot(self):
        start = np.r_[np.zeros(14), .012]
        plant = Plant(start, start*0.)
        end = start.copy()
        end[3] = .32
        middle = (start + end)/2
        original = plant.pump
        def load_step(dt):
            if 1.0 < plant.clock.t < 1.09:
                plant.lag[3] = .073
            original(dt)
        plant.pump = load_step
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(start))
            player.follow([middle, end])
            result = player.settled(tuple(end))
            self.assertTrue(any(c.args[0]=='tracking_catch_up' for c in log.call_args_list))
            self.assertLessEqual(max(abs(end-result)), ARM_TOL)

    def test_large_transient_error_waits_for_motion_and_resumes_the_trim(self):
        initial = np.r_[np.zeros(14), .012]
        measured = initial.copy()
        measured[3] -= .15
        plant = Plant(measured, initial - measured)
        pump = plant.pump
        def recover(dt):
            if plant.clock.t > .65:
                plant.lag[3] = 0.
            pump(dt)
        plant.pump = recover
        goal = initial.copy()
        goal[3] = .016
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(initial))
            player.follow([goal], correcting=True)
            result = player.settled(tuple(goal))
            self.assertLess(abs(result[3] - goal[3]), ARM_TOL)
            self.assertTrue(any(c.args[0] == 'waiting_for_encoder_response' for c in log.call_args_list))

    def test_opening_waits_for_measured_shelf_pose(self):
        start = np.r_[np.zeros(14), .009]
        open_target = start.copy()
        open_target[-1] = .028
        plant = Plant(start, np.zeros_like(start))
        # A transient pose disagreement recovers while the gripper stays put.
        plant.tip_error = lambda q, _: (.009 if .30 < plant.clock.t < .80 else 0., 0.)
        widths = []
        pump = plant.pump
        def observe(dt):
            pump(dt)
            if .40 < plant.clock.t < .75:
                widths.append(plant.source[-1])
        plant.pump = observe
        with patch('motion.time.monotonic', side_effect=lambda:plant.clock.t), patch('motion.report') as log:
            player = Player(plant, tuple(start))
            player.seated = True
            player.seat_anchor = tuple(start)
            player.follow([open_target])
            self.assertTrue(any(c.args[0]=='shelf_pose_catch_up' for c in log.call_args_list))
            self.assertGreater(len(widths), 3)
            self.assertLess(np.ptp(widths), 1e-8)
            self.assertAlmostEqual(player.command[-1], .028)

    def test_missing_third_release_is_rejected_before_the_first_motion(self):
        from taught import load_route, stages_from_recording
        data = load_route()
        segments = data['packets'][2]['segments']
        segments[:] = [s for s in segments if s['name'] != 'open']
        with self.assertRaisesRegex(ValueError, 'Packet 3'):
            stages_from_recording(data, (0.,) * 15)

    def test_registered_route_holds_until_release_and_has_three_separate_grasps(self):
        from taught import load_route, stages_from_recording
        from route import PINCH
        data = load_route()
        rest = tuple(np.zeros(15))
        stages = stages_from_recording(data, rest)
        self.assertEqual(stages[-1].targets[-1][:-1], rest[:-1])
        for i in (1,2,3):
            packet = [s for s in stages if s.packet == i]
            names = [s.name for s in packet]
            self.assertEqual(names.count('grasp'), 1)
            self.assertEqual(names.count('release_on_shelf'), 1)
            release = names.index('release_on_shelf')
            self.assertEqual(names[release-1], 'seat_on_shelf')
            self.assertTrue(all(q[-1] == PINCH for s in packet[names.index('grasp'):release] for q in s.targets))
            self.assertEqual(packet[release].targets[-1][:-1], packet[release-1].targets[-1][:-1])
            self.assertGreater(packet[release].targets[-1][-1], PINCH)
        self.assertLess(data['grasp_offset_packet_m'][2], 0.)

if __name__ == '__main__':
    unittest.main()
