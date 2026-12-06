"""Regression checks for robust residual scaling and top-one-percent pooling."""

import unittest

import numpy as np
import torch

from .normal_error import (
    MAD_SCALE,
    SCALE_FLOOR,
    adjust_error,
    adjusted_prediction,
    adjusted_prediction_torch,
    fit_reference,
    top_pixels,
)


class NormalErrorTests(unittest.TestCase):
    def test_signed_pooling_when_the_top_percent_includes_a_negative(self):
        # A 200-pixel map pools two values. Only one pixel exceeds the median.
        error = np.zeros((10, 20), dtype=np.float32)
        error[0, 0] = 3
        median = np.ones_like(error)
        scale = np.ones_like(error)
        for clip, expected_score in ((True, 1.0), (False, 0.5)):
            score, heatmap = adjusted_prediction(error, median, scale, clip=clip)
            tensor_score, tensor_map = adjusted_prediction_torch(
                torch.from_numpy(error), torch.from_numpy(median), torch.from_numpy(scale), clip=clip,
            )
            self.assertEqual(score, expected_score)
            self.assertEqual(tensor_score.item(), expected_score)
            np.testing.assert_array_equal(tensor_map.numpy(), heatmap)
            self.assertEqual(heatmap.min(), 0 if clip else -1)

    def test_reference_uses_median_and_guards_zero_variation(self):
        training = np.array([[[0.1, 0.1]], [[0.1, 0.2]], [[0.9, 0.3]]], dtype=np.float32)
        median, scale = fit_reference(training)
        np.testing.assert_allclose(median, [[0.1, 0.2]])
        np.testing.assert_allclose(scale, [[SCALE_FLOOR, MAD_SCALE * 0.1]])
        adjusted = adjust_error(np.array([[0.12, 0.1]], dtype=np.float32), median, scale)
        np.testing.assert_allclose(adjusted, [[2, 0]], atol=1e-6)
        self.assertEqual(adjusted.dtype, np.float32)

    def test_top_pixels_rounds_up_and_keeps_the_largest_errors(self):
        heatmap = np.arange(224 * 224, dtype=np.float32).reshape(224, 224)
        selected = heatmap.ravel()[top_pixels(heatmap)]
        self.assertEqual(selected.size, 502)
        np.testing.assert_array_equal(np.sort(selected), heatmap.ravel()[-502:])


if __name__ == "__main__":
    unittest.main()
