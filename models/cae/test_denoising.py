"""Exercise paired corruptions on normalized RGB training inputs."""

import unittest

import torch

from .train_denoising import TextureCorruption


class TextureCorruptionTests(unittest.TestCase):
    def test_corruptions_match_the_mask_and_preserve_clean_targets(self):
        original = torch.rand((8, 3, 224, 224), generator=torch.Generator().manual_seed(42))
        untouched = original.clone()
        for family in ("mixed", "color", "shift", "scratch"):
            changed, mask = TextureCorruption(4301, original.device)(original, family)
            replay, replay_mask = TextureCorruption(4301, original.device)(original, family)
            self.assertEqual(tuple(mask.shape), (8, 224, 224))
            self.assertTrue(mask.any())
            if family == "mixed":
                self.assertTrue((~mask.flatten(1).any(dim=1)).any())
            self.assertTrue(((changed >= 0) & (changed <= 1)).all())
            self.assertTrue(torch.equal(original, untouched))
            self.assertTrue(torch.equal(changed, replay))
            self.assertTrue(torch.equal(mask, replay_mask))
            self.assertTrue(torch.equal(changed.masked_select(~mask[:, None]),
                                        original.masked_select(~mask[:, None])))
