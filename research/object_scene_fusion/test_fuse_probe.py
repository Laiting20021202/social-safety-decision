"""Fresh-exposure evidence must never be manufactured from replay masks."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fuse_probe import verified_mask


class ExposureTest(unittest.TestCase):
    def test_matching_frame_is_accepted_and_cross_frame_inputs_are_rejected(self):
        sample = {
            "rgb": np.full((12, 16, 3), 70, "u1"),
            "q": np.zeros(16),
            "tick": 24,
            "seq": 2,
        }
        record = {
            "mask": np.ones((12, 16), bool),
            "q": sample["q"],
            "tick": 24,
            "seq": 2,
            "stamp_ns": 1200000000,
            "rgb_source_sha256": hashlib.sha256(sample["rgb"].tobytes()).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mask.npz"
            np.savez(path, **record)
            self.assertTrue(verified_mask(path, sample, 1200000000).all())
            for key, value in [
                ("stamp_ns", -1),
                ("seq", 3),
                ("q", np.ones(16)),
                ("rgb_source_sha256", "unrelated"),
                ("mask", np.ones((12, 16), "u1")),
            ]:
                with self.subTest(field=key):
                    np.savez(path, **dict(record, **{key: value}))
                    with self.assertRaises(ValueError):
                        verified_mask(path, sample, 1200000000)


if __name__ == "__main__":
    unittest.main()
