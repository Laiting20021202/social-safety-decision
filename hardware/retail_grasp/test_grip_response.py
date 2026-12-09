import unittest

from grip import LOAD_BAND, GripContactLost, PositionGrip
from grip_response import GripResponse


class LoadedResponseTests(unittest.TestCase):
    def test_forecast_requires_both_shaft_load_loss_and_decreasing_deflection(self):
        predictor = GripResponse()
        band = LOAD_BAND / predictor.stiffness
        def result(fall, deficit):
            predictor.history.clear()
            return [predictor.anticipates_loss(i*.02, .0048 - fall*i/20, band*deficit, band)
                    for i in range(21)]
        self.assertTrue(result(.00024, .75)[-1])
        self.assertFalse(any(result(0., .95)))
        self.assertFalse(any(result(.0005, .1)))
        # A fresh sample following a gap cannot extrapolate the old slope.
        self.assertFalse(predictor.anticipates_loss(1., .0038, band*.9, band))

    def test_tracking_a_squeezed_pouch_cannot_supply_a_false_slip_trend(self):
        predictor = GripResponse()
        band = LOAD_BAND / predictor.stiffness
        for i in range(50):
            command = .0092-i*.00003
            measured = .0143-i*.00003
            self.assertFalse(predictor.anticipates_loss(i*.02, measured-command, band*.9, band))


    def test_ros_grasp_requires_held_displacement_and_detects_lost_contact(self):
        grip = PositionGrip(.030)
        self.assertFalse(grip.acquire((0., .025, 0.), .024))
        self.assertFalse(grip.acquire((.1, .015, 0.), .010))
        self.assertTrue(grip.acquire((.51, .015, 0.), .010))
        self.assertIsNone(grip.check((.6, .014, 0.)))
        with self.assertRaises(GripContactLost):
            grip.check((.7, .010, 0.))


if __name__ == '__main__':
    unittest.main()
