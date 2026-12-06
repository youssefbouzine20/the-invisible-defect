"""Check that both frozen scoring branches use the same residual."""

import unittest

import torch

from .coarse_scoring import coarse_rgb_kernel, coarse_rgb_map, pooling
from .combined_scoring import dual_prediction, fine_coarse_prediction
from .normal_error import adjusted_prediction_torch


class CombinedScoringTests(unittest.TestCase):
    def test_dual_returns_adjusted_score_and_ungated_coarse_map(self):
        residual = torch.arange(224.0).repeat(224, 1)[None] / 224
        kernel = coarse_rgb_kernel(residual.device)
        median, scale = torch.full_like(residual[0], 2), torch.full_like(residual[0], 0.1)
        score, heatmap = dual_prediction(residual, kernel, median, scale)
        expected, _ = adjusted_prediction_torch(residual[0], median, scale)
        torch.testing.assert_close(score, expected)
        torch.testing.assert_close(heatmap, coarse_rgb_map(residual, kernel))
        self.assertEqual(score.item(), 0)
        self.assertGreater(heatmap.max().item(), 0)

    def test_fusion_pools_the_blended_map_instead_of_blending_pooled_scores(self):
        residual = torch.zeros(1, 224, 224)
        residual[:, 3:8, 3:8] = 1
        coarse = torch.zeros_like(residual)
        coarse[:, 40:80, 40:80] = 0.4
        score, heatmap = fine_coarse_prediction(residual, coarse)
        torch.testing.assert_close(heatmap, (residual + coarse) * 0.5)
        torch.testing.assert_close(score, pooling(heatmap))
        self.assertNotAlmostEqual(score.item(), ((pooling(residual) + pooling(coarse)) * 0.5).item())
