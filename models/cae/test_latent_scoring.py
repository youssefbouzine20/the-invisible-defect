"""Check latent coordinate alignment and Mahalanobis distance."""

import unittest

import numpy as np
import torch

from .coarse_scoring import coarse_rgb_kernel
from .latent_scoring import (
    coarse_rgb_map,
    gaussian,
    latent_map,
    paired_auc_interval,
    upsample_grid,
)


class LatentScoringTests(unittest.TestCase):
    def test_latent_peak_and_coarse_rgb_center_align(self):
        grid = torch.zeros(1, 28, 28)
        grid[0, 12, 17] = 1
        heat = upsample_grid(grid)
        self.assertEqual(heat.shape, (1, 224, 224))
        self.assertEqual(heat.argmax().item(), 96 * 224 + 136)
        self.assertEqual(heat[0, 96, 140].item(), 0.5)
        grid[0, -1, -1] = 2
        torch.testing.assert_close(upsample_grid(grid)[0, 216:, 216:], torch.full((8, 8), 2.0))
        residual = torch.arange(224.0)[None, None].expand(1, 224, 224)
        coarse = coarse_rgb_map(residual, coarse_rgb_kernel(residual.device))
        self.assertEqual(coarse[0, 96, 136].item(), 136.0)

    def test_coarse_rgb_preserves_constant_maps_at_borders(self):
        residual = torch.stack([torch.full((224, 224), level) for level in (0.25, 0.5)])
        torch.testing.assert_close(coarse_rgb_map(residual, coarse_rgb_kernel(residual.device)), residual)

    def test_whitening_matches_quadratic_distance_for_correlated_channels(self):
        vectors = torch.rand(32, 4, generator=torch.Generator().manual_seed(42))
        vectors[:, 3] = vectors[:, 1]
        mean, covariance, whitening = gaussian(vectors)
        point = vectors[0].double()
        encoded = point[None, :, None, None].expand(1, 4, 28, 28)
        delta = point - mean
        expected = (delta @ torch.linalg.solve(covariance, delta)).sqrt()
        torch.testing.assert_close(latent_map(encoded, mean, whitening)[0, 96, 136], expected)
        _, flat_covariance, _ = gaussian(torch.ones(16, 4))
        self.assertTrue((flat_covariance.diagonal() > 0).all())

    def test_paired_bootstrap_counts_ties(self):
        labels = np.array([False, True])
        equal = np.array([1.0, 1.0])
        separated = np.array([0.0, 1.0])
        self.assertEqual(paired_auc_interval(labels, equal, separated),
                         {"delta": 0.5, "ci95": [0.5, 0.5]})
