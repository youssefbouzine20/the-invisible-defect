"""Check checkpoint compatibility and gradient diagnostics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .evaluate_spatial import gradient_alignment
from .export import load_checkpoint
from .model import BottleCAE


class SpatialTests(unittest.TestCase):
    def test_gradient_alignment_distinguishes_matching_and_reversed_edges(self):
        image = np.random.default_rng(42).random((3, 16, 16))
        identical = gradient_alignment(image, image)
        reversed_edges = gradient_alignment(image, 1 - image)
        for axis in ("horizontal", "vertical"):
            self.assertAlmostEqual(identical[axis]["cosine"], 1)
            self.assertEqual(identical[axis]["gradient_mae"], 0)
            self.assertAlmostEqual(reversed_edges[axis]["cosine"], -1)

    def test_old_and_spatial_checkpoints_reload_their_architecture(self):
        for spatial, latent in ((False, (16, 14, 14)), (True, (4, 28, 28))):
            torch.manual_seed(42)
            model = BottleCAE(spatial=spatial).eval()
            image = torch.rand(1, 3, 224, 224)
            with torch.inference_mode():
                self.assertEqual(tuple(model.encoder(image).shape[1:]), latent)
                expected = model(image)
                self.assertEqual(tuple(expected.shape), tuple(image.shape))
            metadata = {"architecture_id": "spatial-cae4"} if spatial else {}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.pt"
                torch.save({"weights": model.state_dict(), "metadata": metadata}, path)
                loaded, _ = load_checkpoint(path, torch.device("cpu"))
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(image), expected, rtol=0, atol=0)
