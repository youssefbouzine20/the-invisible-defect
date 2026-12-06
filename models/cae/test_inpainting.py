import unittest

import torch

from .inpainting import IMAGE_SIZE, PHASES, MaskedReconstruction, phase_masks


class InpaintingTests(unittest.TestCase):
    def test_each_pixel_is_hidden_once_and_only_hidden_predictions_are_used(self):
        device = torch.device("cpu")
        masks = phase_masks(device)
        self.assertTrue(torch.all(masks.sum(0) == 1))
        self.assertTrue(torch.all(masks.sum((1, 2)) == IMAGE_SIZE ** 2 // PHASES))
        images = torch.ones((2, 3, IMAGE_SIZE, IMAGE_SIZE))
        masked = MaskedReconstruction([0.25, 0.5, 0.75], device)
        model = torch.nn.Identity()
        expected = masked.fill.expand_as(images)
        torch.testing.assert_close(masked.reconstruct(model, images), expected)
        score, heatmap = masked.score(model, images)
        torch.testing.assert_close(score, torch.full_like(score, 0.5))
        torch.testing.assert_close(heatmap, torch.full_like(heatmap, 0.5))
        for training in (True, False):
            self.assertEqual(masked.loss(model, images, training).item(), 0.5)
