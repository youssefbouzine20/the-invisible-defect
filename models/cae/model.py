"""Convolutional autoencoder and frozen scoring rule for 224 x 224 RGB images."""

import torch
from torch import nn


class BottleCAE(nn.Module):
    """Compress an RGB image to 16 x 14 x 14 and reconstruct its full frame."""

    def __init__(self, *, spatial=False):
        super().__init__()
        encoder_widths = (32, 64, 96) if spatial else (32, 64, 96, 128)
        decoder_widths = (64, 32, 16) if spatial else (96, 64, 32, 16)
        latent_channels = 4 if spatial else 16
        encoder = []
        channels = 3
        for width in encoder_widths:
            encoder.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.ReLU()])
            channels = width
        encoder.append(nn.Conv2d(channels, latent_channels, 1))
        self.encoder = nn.Sequential(*encoder)

        decoder = []
        channels = latent_channels
        for width in decoder_widths:
            decoder.extend([
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(channels, width, 3, padding=1),
                nn.ReLU(),
            ])
            channels = width
        decoder.extend([nn.Conv2d(channels, 3, 1), nn.Sigmoid()])
        self.decoder = nn.Sequential(*decoder)

    def forward(self, images):
        return self.decoder(self.encoder(images))


def reconstruction_error(images, reconstructions):
    return (images - reconstructions).abs().mean(dim=1)


def reconstruction_scores(images, reconstructions):
    """Return one raw image score and one spatial error map per image."""
    maps = reconstruction_error(images, reconstructions)
    pixels = maps.flatten(1)
    k = (pixels.shape[1] + 99) // 100
    scores = pixels.topk(k, dim=1).values.mean(dim=1)
    return scores, maps


@torch.inference_mode()
def predict(model, images):
    """Score a batch of prepared images on the same device as the model."""
    return reconstruction_scores(images, model(images))
