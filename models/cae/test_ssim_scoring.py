"""Check the SSIM scorer against independent Gaussian moments."""

import unittest

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from .ssim_scoring import StructuralError


class StructuralErrorTests(unittest.TestCase):
    def test_reflected_rgb_map_and_top_percent_match_reference(self):
        device = torch.device("cpu")
        rng = np.random.default_rng(42)
        rgb = rng.random((3, 24, 31), dtype=np.float32)
        altered = rgb.copy()
        altered[0, :6, :9] = 0.1
        score, heatmap = StructuralError(device)(torch.from_numpy(rgb)[None], torch.from_numpy(altered)[None])

        def smooth(values):
            return gaussian_filter(values, sigma=(0, 1.5, 1.5), radius=(0, 5, 5), mode="mirror")

        x, y = rgb.astype(np.float64), altered.astype(np.float64)
        mx, my = smooth(x), smooth(y)
        vx, vy = smooth(x * x) - mx * mx, smooth(y * y) - my * my
        cov = smooth(x * y) - mx * my
        expected = 1 - ((2 * mx * my + 0.0001) * (2 * cov + 0.0009)
                        / ((mx * mx + my * my + 0.0001) * (vx + vy + 0.0009))).mean(axis=0)
        self.assertEqual(tuple(heatmap.shape), (1, 24, 31))
        np.testing.assert_allclose(heatmap[0].numpy(), expected, atol=2e-6)
        self.assertAlmostEqual(score.item(), np.sort(expected.ravel())[-8:].mean(), places=6)

    def test_identical_images_have_zero_error(self):
        x = torch.rand(1, 3, 18, 21)
        score, heatmap = StructuralError(x.device)(x, x)
        self.assertEqual(score.item(), 0)
        self.assertEqual(int(heatmap.count_nonzero()), 0)

    def test_training_map_matches_scoring_and_has_finite_gradients(self):
        generator = torch.Generator().manual_seed(42)
        image = torch.rand(2, 3, 16, 20, generator=generator)
        reconstruction = torch.rand(image.shape, generator=generator).requires_grad_()
        scorer = StructuralError(image.device)
        training_map = scorer.heatmap(image, reconstruction)
        _, scoring_map = scorer(image, reconstruction)
        torch.testing.assert_close(training_map, scoring_map)
        training_map.mean().backward()
        self.assertTrue(torch.isfinite(reconstruction.grad).all())
        self.assertGreater(reconstruction.grad.abs().sum().item(), 0)
