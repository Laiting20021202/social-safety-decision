"""Verify the isolated simulation contact head and its missing-input behavior."""
import json
from pathlib import Path
import unittest

import numpy as np

from contact_head import ContactHead, fit


DATA = Path(__file__).resolve().parents[2]/"results/three_bag_imitation"


class GripLoadTest(unittest.TestCase):
    def test_rebuild_disjoint_sources(self):
        data = json.loads((DATA/"contact-head-samples.json").read_text())
        model = json.loads((DATA/"contact-head.json").read_text())
        repeated = fit(data)
        self.assertFalse(set(repeated["train_seeds"]) & set(repeated["heldout_seeds"]))
        np.testing.assert_allclose(repeated["coefficients"], model["coefficients"], atol=1e-11)
        self.assertEqual(repeated["train_count"]+repeated["heldout_count"],len(data["rows"]))

    def test_mask_and_bounded_trust(self):
        head = ContactHead(DATA/"contact-head.json")
        self.assertFalse(head.estimate(None)["available"])
        args = dict(phase_name="carry", jaws_m=[.010, .012], reference_n=9.94, filtered_n=9.5)
        self.assertTrue(head.estimate(args)["applied"])
        self.assertGreaterEqual(head.estimate(args)["trust_ratio"], .65)
        self.assertLess(head.estimate(args)["trust_ratio"], 1.)
        args["filtered_n"] = 0.
        self.assertEqual(head.estimate(args)["trust_ratio"],1.)
        self.assertFalse(head.estimate(args)["applied"])
        args["filtered_n"] = float("nan")
        with self.assertRaises(ValueError):
            head.estimate(args)


if __name__=="__main__":
    unittest.main()
