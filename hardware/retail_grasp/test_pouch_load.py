import unittest
from unittest.mock import patch

import numpy as np

from grip import FIRM_LEAD, Grip, GripContactLost, TAKEUP_BUDGET, TAKEUP_SPEED
from motion import Player
from route import PINCH
from test_package_resume import CarryFixture


# First-pouch measurements with the old, fixed 4.220 mm command, up to the
# braking event. Time is seconds since verified pickup. Width is per finger.
TRACE = np.array([
    (0., .008647, .5104), (1., .008470, .486), (2., .008180, .452),
    (5., .008050, .432), (10., .007880, .420), (15., .007720, .399),
    (27., .007700, .398), (29., .007540, .374), (31., .007090, .326),
    (33., .006920, .307), (34.93, .006612, .2711),
])
SAVED_COMMAND = .004219993


def held():
    contact = Grip([-.12454], min_width=.0045, closing_from=.02149)
    for stamp in (-.60, -.50, -.40, -.30, -.20, -.10):
        contact.acquire((stamp, TRACE[0,1], TRACE[0,2]), SAVED_COMMAND)
    return contact


class PouchLoadTests(unittest.TestCase):
    def test_supported_load_after_1645_take_up_is_accepted_at_fixed_width(self):
        # Observed with the pouch visibly retained. The second take-up ended
        # at 0.476 Nm, just under that pouch's 0.501 Nm pickup value.
        pickup, original, final = .01085923, .00647913, .00369502
        g = Grip([-.12454], min_width=.0045, closing_from=.021470)
        for stamp in (-.6,-.5,-.4,-.3,-.2,-.1):
            g.acquire((stamp,pickup,.50061), original)
        g.hold, g.last_stamp, g.adjusting_since = final, 2.48, 0.
        floor = original-.0045
        for i in range(101):
            stamp = 2.50+i*.02
            width = max(.007718,.007878-i*.000004)
            shaft = .47619 if i<25 else .46154
            self.assertIsNone(g.check((stamp,width,shaft), takeup_floor=floor))
            if i<19:
                self.assertIsNotNone(g.adjusting_since)
        self.assertIsNone(g.adjusting_since)
        self.assertIsNone(g.lost)
        self.assertEqual(g.hold, final)
        # The same current width without matching commanded take-up is a slip.
        g.hold = original
        with self.assertRaises(GripContactLost):
            for i in range(20):
                g.check((5.+i*.02,.007718,.46154), takeup_floor=floor)

    def test_a_brief_rebound_or_continuing_jaw_motion_cannot_clear_load_timeout(self):
        for moving in (False, True):
            g = held()
            g.last_stamp, g.adjusting_since = 2.48, 0.
            with self.assertRaises(GripContactLost):
                for i in range(50):
                    width = g.width-(i*.00004 if moving else 0.)
                    shaft = .482 if moving or i<6 else .44
                    self.assertIsNone(g.check((2.5+i*.02,width,shaft), takeup_floor=PINCH))

    def test_commanded_compression_from_the_1650_carry_does_not_count_as_slip(self):
        g = Grip([.08058608], min_width=.0045, closing_from=.02328123)
        for i in range(12):
            g.acquire((i*.05,.01432136,.59340659), .00917210)
        g.hold = .00632420
        for i in range(30):
            self.assertIsNone(g.check((.60+i*.02,.01130803,.57387057), takeup_floor=.00467210))
            self.assertIsNone(g.lost)
        self.assertEqual(g.hold, .00632420)

    def test_recorded_creep_is_corrected_without_reopening_in_the_arm_spline(self):
        start = (0.,)*14 + (SAVED_COMMAND,)
        plant = CarryFixture('retained')
        plant.source[-1] = plant.q[-1] = SAVED_COMMAND
        readings = []
        original_state = plant.state
        def state():
            stamp, q, velocity = original_state()
            t = plant.clock.t
            width = np.interp(t, TRACE[:,0], TRACE[:,1])
            old_torque = np.interp(t, TRACE[:,0], TRACE[:,2])
            # Counterfactual response to a new command, using the fixture's
            # shaft stiffness. Only the fixed-command trace is measured.
            torque = old_torque + 119.*(SAVED_COMMAND-plant.source[-1])
            plant.finger_sample = t, width, torque
            readings.append((t, width, torque, plant.source[-1]))
            return stamp, (*q[:-1], width), velocity
        plant.state = state
        with patch('motion.time.monotonic', side_effect=lambda: plant.clock.t), patch('motion.report', plant.log):
            player = Player(plant, start)
            player.lease.mock = True
            player.taught, player.packet, player.grip = True, 1, held()
            player.pickup_hold = SAVED_COMMAND
            # A long segment with reversals exercises precomputed arm windows.
            player.follow([(*start[:3], q, *start[4:]) for q in (.9,-.9,.8,-.8)])
            player.settled((*start[:3],-.8,*start[4:]))
        self.assertGreater(readings[-1][0], TRACE[-1,0])
        self.assertIn('package_grip_reloaded', plant.events)
        self.assertNotIn('package_contact_hold', plant.events)
        self.assertGreater(min(shaft for _,_,shaft,_ in readings), .43)
        self.assertLessEqual(max(shaft for _,_,shaft,_ in readings), .54)
        commands = plant.width_commands
        self.assertGreater(len(commands), 5)
        for (t0,old),(t1,new) in zip(commands,commands[1:]):
            self.assertLessEqual(new, old+1e-12)
            self.assertLessEqual(old-new, TAKEUP_SPEED*(t1-t0)+1e-10)
        self.assertGreaterEqual(player.command[-1], max(PINCH,SAVED_COMMAND-TAKEUP_BUDGET))
        self.assertLess(player.command[-1], SAVED_COMMAND-.0015)
        self.assertTrue(all(w-c <= FIRM_LEAD+1e-8 for _,w,_,c in readings))

    def test_unresponsive_load_hits_bounded_hold_and_missing_contact_is_not_chased(self):
        g = held()
        floor = g.hold-.0003
        with self.assertRaisesRegex(GripContactLost, 'bounded take-up'):
            for i in range(300):
                new = g.check((i*.02,.0084,.45), takeup_floor=floor)
                if new is not None:
                    self.assertGreaterEqual(new, floor)
                    g.hold = new
        self.assertAlmostEqual(g.hold, floor)
        g = held()
        with self.assertRaises(GripContactLost):
            for i in range(40):
                # Residual force and width are taken from the operator-confirmed drop.
                self.assertIsNone(g.check((i*.02,.005153,.1001), takeup_floor=PINCH))

    def test_no_take_up_at_shelf_on_repeat_frames_or_above_the_load_limit(self):
        g = held()
        for i in range(100):
            self.assertIsNone(g.check((i*.02,.0082,.44)))
        for _ in range(100):
            self.assertIsNone(g.check((2.,.0082,.44), takeup_floor=PINCH))
        with self.assertRaisesRegex(RuntimeError, '扭矩超限'):
            g.check((2.10,.0084,.80), takeup_floor=PINCH)
