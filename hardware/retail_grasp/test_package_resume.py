import unittest
from unittest.mock import patch

import numpy as np

from grip import Grip
from motion import OperatorStop, Player, TrackingLag
from test_tracking import Plant


# Per-finger readings immediately before and after the 15:14 carry interruption.
PICKUP_WIDTH, HOLD, PICKUP_SHAFT = .009929584, .005502804, .5054945
SHIFTED_WIDTH, SHIFTED_SHAFT = .006307169, .0903541


class CarryFixture(Plant):
    def __init__(self, response):
        super().__init__(np.r_[np.zeros(14), HOLD], np.zeros(15))
        self.stage = 'bag1/carry_to_shelf'
        self.mock = False
        self.response = response
        self.events = {}
        self.arm_commands = []
        self.width_commands = []
        self.finger_sample = None

    def state(self):
        t = self.clock.t
        command = self.source[-1]
        if t < 1.:
            width, shaft = PICKUP_WIDTH, PICKUP_SHAFT
        elif self.response == 'dropped':
            width, shaft = command, .015
        elif self.response == 'never reloads':
            width, shaft = SHIFTED_WIDTH, SHIFTED_SHAFT
        elif self.response == 'overload':
            width, shaft = SHIFTED_WIDTH, .80
        else:
            width = SHIFTED_WIDTH
            shaft = SHIFTED_SHAFT + (HOLD - command) * 120.
        self.finger_sample = t, width, shaft
        _, q, velocity = super().state()
        return self.next_stamp, (*q[:-1], width), velocity

    def create_publisher(self, kind, topic, depth):
        publisher = super().create_publisher(kind, topic, depth)
        publish = publisher.publish
        def record(msg):
            if hasattr(msg, 'data'):
                self.width_commands.append((self.clock.t, msg.data[0]))
            else:
                self.arm_commands.append((self.clock.t, tuple(msg.points[0].positions)))
            publish(msg)
        publisher.publish = record
        return publisher

    def log(self, event, **kwargs):
        self.events[event] = self.clock.t, kwargs


class PackageResumeTests(unittest.TestCase):
    def carry(self, response, expected_error=None):
        plant = CarryFixture(response)
        start = tuple(plant.source)
        first, second = list(start), list(start)
        first[3], second[3] = .25, -.04
        with patch('motion.time.monotonic', side_effect=lambda:plant.clock.t), patch('motion.report', plant.log):
            player = Player(plant, start)
            player.taught, player.packet = True, 1
            player.grip = Grip([-.129426], min_width=.0045, closing_from=.02147)
            self.assertTrue(any(player.grip.acquire((i*.05-1., PICKUP_WIDTH, PICKUP_SHAFT), HOLD)
                                for i in range(12)))
            player.pickup_hold = HOLD
            first_token = None
            if response in ('speed sample', 'physically displaced'):
                base_state = plant.state
                def state():
                    nonlocal first_token
                    stamp, q, v = base_state()
                    prompt = plant.events.get('awaiting_package_resume')
                    if prompt and first_token is None:
                        first_token = prompt[1]['token']
                    if prompt and prompt[1]['token'] == first_token and plant.clock.t-prompt[0] > .16:
                        if response == 'physically displaced':
                            return stamp, (q[0]+.04, *q[1:]), v
                        player.lease.resume = first_token.encode()
                        return stamp, q, (.080, *v[1:]) if 'package_resume_confirmation_revoked' not in plant.events else v
                    return stamp, q, v
                plant.state = state
            def operator():
                if 'awaiting_package_resume' in plant.events:
                    when, event = plant.events['awaiting_package_resume']
                    if plant.clock.t - when > .5:
                        if response == 'cancel':
                            raise OperatorStop('stop-all')
                        if response == 'no feedback':
                            raise RuntimeError('stale joint feedback')
                        if response != 'no confirmation':
                            player.lease.resume = event['token'].encode()
                        else:
                            player.lease.resume = b'RESUME-not-this-hold'
            player.lease.check = operator
            if expected_error is None:
                player.follow([first, second])
                result = player.settled(second)
                self.assertAlmostEqual(result[3], second[3], delta=.015)
                self.assertEqual(player.command[-1], player.grip.hold)
            else:
                with self.assertRaisesRegex(*expected_error):
                    player.follow([first, second])
        return plant, player

    def test_single_velocity_sample_freezes_commands_and_requires_a_new_confirmation(self):
        plant, player = self.carry('speed sample')
        revoked = plant.events['package_resume_confirmation_revoked'][0]
        new_prompt = plant.events['awaiting_package_resume'][0]
        restored = plant.events['package_contact_restored'][0]
        hold = plant.events['package_contact_hold'][0]
        self.assertGreaterEqual(new_prompt-revoked,.30)
        self.assertGreaterEqual(restored-new_prompt,.5)
        self.assertFalse(any(hold <= t < restored for t,_ in plant.arm_commands))
        self.assertFalse(any(hold <= t < new_prompt+.5 for t,_ in plant.width_commands))
        self.assertEqual(player.grip_recoveries,1)

    def test_measured_displacement_during_handover_remains_a_hard_stop(self):
        plant, player = self.carry('physically displaced', (TrackingLag,'手臂確實偏移'))
        self.assertEqual(player.grip_recoveries,0)
        hold = plant.events['package_contact_hold'][0]
        self.assertFalse(any(t >= hold for t,_ in plant.arm_commands))
        self.assertFalse(any(t >= hold for t,_ in plant.width_commands))

    def test_soft_pouch_reverified_and_unvisited_turn_completed(self):
        plant, player = self.carry('retained')
        hold = plant.events['package_contact_hold'][0]
        prompt = plant.events['awaiting_package_resume'][0]
        restored, record = plant.events['package_contact_restored']
        self.assertGreater(prompt-hold, .68)
        self.assertFalse(any(hold <= t < restored for t, _ in plant.arm_commands))
        self.assertFalse(any(hold <= t < prompt+.5 for t, _ in plant.width_commands))
        self.assertGreaterEqual(max(q[3] for t,q in plant.arm_commands if t >= restored), .24)
        widths = [w for t,w in plant.width_commands if t >= hold]
        self.assertTrue(widths)
        self.assertGreaterEqual(min(widths), HOLD-.0045)
        self.assertLess(max(widths), HOLD)
        self.assertGreaterEqual(record['shaft_nm'], .50)
        self.assertAlmostEqual(record['width_m'], SHIFTED_WIDTH)
        self.assertEqual(player.grip_recoveries, 1)

    def test_overload_stops_before_any_regrip_confirmation(self):
        plant, player = self.carry('overload', (RuntimeError, '扭矩超限'))
        self.assertNotIn('awaiting_package_resume', plant.events)
        self.assertEqual(player.grip_recoveries, 0)

    def test_take_up_cannot_ratchet_past_the_pickup_budget_or_resume_on_timeout(self):
        plant, player = self.carry('never reloads', (TrackingLag, '未量到持續夾持'))
        hold = plant.events['package_contact_hold'][0]
        self.assertAlmostEqual(min(w for t,w in plant.width_commands if t >= hold), HOLD-.0045)
        self.assertFalse(any(t >= hold for t,_ in plant.arm_commands))
        self.assertEqual(player.grip_recoveries, 0)

    def test_dropped_bag_cancel_stale_feedback_and_missing_confirmation_stay_held(self):
        for response, error in [('dropped', (TrackingLag, '接觸不足')),
                                ('cancel', (OperatorStop, 'stop-all')),
                                ('no feedback', (RuntimeError, 'stale joint feedback')),
                                ('no confirmation', (TrackingLag, '60 秒'))]:
            with self.subTest(response=response):
                plant, player = self.carry(response, error)
                hold = plant.events['package_contact_hold'][0]
                self.assertIn('awaiting_package_resume', plant.events)
                self.assertFalse(any(t >= hold for t,_ in plant.arm_commands))
                self.assertFalse(any(t >= hold for t,_ in plant.width_commands))
                self.assertEqual(player.grip_recoveries, 0)
