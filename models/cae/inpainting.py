"""Four-mask reconstruction and training objective for the Carpet pilot."""

import torch

from .model import reconstruction_scores

IMAGE_SIZE = 224
TILE_SIZE = 28
PHASES = 4


def phase_masks(device):
    """Mark hidden pixels in each of four complementary tile masks."""
    tile = torch.arange(IMAGE_SIZE, device=device) // TILE_SIZE % 2
    phase = 2 * tile[:, None] + tile[None, :]
    return phase == torch.arange(PHASES, device=device)[:, None, None]


class MaskedReconstruction:
    def __init__(self, fill, device, seed=42):
        self.masks = phase_masks(device)
        self.fill = torch.as_tensor(fill, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.random = torch.Generator(device=device).manual_seed(seed)

    def reconstruct(self, model, images):
        masks = self.masks[:, None, None]
        hidden = torch.where(masks, self.fill, images.unsqueeze(0))
        predictions = model(hidden.flatten(0, 1)).reshape(PHASES, *images.shape)
        return torch.where(masks, predictions, 0).sum(dim=0)

    def loss(self, model, images, training):
        if not training:
            return (self.reconstruct(model, images) - images).abs().mean()
        phases = torch.randint(PHASES, (len(images),), device=images.device, generator=self.random)
        masks = self.masks[phases].unsqueeze(1)
        reconstruction = model(torch.where(masks, self.fill, images))
        return ((reconstruction - images).abs() * masks).mean() * PHASES

    def score(self, model, images):
        return reconstruction_scores(images, self.reconstruct(model, images))


def from_metadata(metadata, device):
    fill = metadata.get("mask_fill_rgb")
    return None if fill is None else MaskedReconstruction(fill, device, metadata["seed"])
