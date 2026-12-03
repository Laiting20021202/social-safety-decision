"""Validate the two published checkpoints against the same causal observation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from multimodal_policy import ActionChunkTransformer, Predictor, features


MODELS = Path(__file__).resolve().parents[2]/"results/three_bag_imitation"


class MultimodalTest(unittest.TestCase):
    def test_exported_models_and_masks(self):
        torch.set_num_threads(1)
        r = json.loads((MODELS/"multimodal-training.json").read_text())
        self.assertNotIn(r["test_session"], r["train_sessions"])
        for file, digest in r["models"].items():
            self.assertEqual(hashlib.sha256((MODELS/file).read_bytes()).hexdigest(), digest)
        q = np.array([-.01, -.6, 1., .3, .75, -.4, 0., .004])
        color = np.zeros((2, 24, 32, 3), np.uint8)
        grid = np.zeros((2, 4, 4, 4), np.float32)
        for method in ("act", "rbf"):
            controller = Predictor(MODELS, method)
            args = color, grid, q, [0.]*7+[np.nan], "carry", .7
            a = controller.predict(*args)
            np.testing.assert_array_equal(a, controller.predict(*args))
            self.assertEqual(a.shape, (8, 8))
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue(np.isfinite(controller.predict(None, None, q, None, "return", 0.)).all())
        _, _, masked = features(None, None, q, [0.]*7+[np.nan], "carry", .7)
        self.assertEqual(masked[23:26].tolist(), [0, 0, 0])
        with self.assertRaises(ValueError):
            features(color, grid+np.nan, q, None, "carry", .5)

    def test_portable_temporal_runtime_detects_changed_head(self):
        from temporal_env import prepare
        manifest = json.loads((MODELS/"temporal-runtime.json").read_text())
        archive = MODELS/"thin-chest-runtime.zip"
        with tempfile.TemporaryDirectory() as directory:
            runtime = prepare(archive, manifest, Path(directory))
            head = runtime/"weights/thin/chest.pt"
            self.assertEqual(hashlib.sha256(head.read_bytes()).hexdigest(),
                             json.loads((MODELS/"multimodal-training.json").read_text())["grid_head_sha256"])
            head.write_bytes(b"wrong head")
            with self.assertRaisesRegex(ValueError, "digest"):
                prepare(archive, manifest, Path(directory))

    def test_action_posterior_training_and_causal_prior(self):
        torch.manual_seed(13)
        net = ActionChunkTransformer().eval()
        x = torch.rand(2, 2, 3, 24, 32), torch.rand(2, 2, 4, 4, 4), torch.rand(2, 28)
        target = torch.rand(2, 8, 8)
        post, kl = net(*x, target)
        self.assertGreater(kl.item(), 0.)
        (post.mean()+kl).backward()
        self.assertTrue(net.mu_logvar.weight.grad.abs().sum() > 0)
        prior, _ = net(*x)
        self.assertFalse(torch.equal(prior, post))


if __name__ == "__main__":
    unittest.main()
