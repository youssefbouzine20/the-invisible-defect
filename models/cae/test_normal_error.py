"""Regression checks for robust residual scaling and top-one-percent pooling."""

import unittest

import numpy as np

from .normal_error import (
    MAD_SCALE,
    SCALE_FLOOR,
    adjust_error,
    fit_reference,
    top_pixels,
)


class NormalErrorTests(unittest.TestCase):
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
