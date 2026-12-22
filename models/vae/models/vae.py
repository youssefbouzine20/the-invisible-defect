import torch
import torch.nn as nn
from typing import Tuple


class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder (ConvVAE) for Visual Anomaly Detection.
    Designed for 224x224 RGB industrial inspection images (MVTec AD, all 15 categories).

    Architecture (unchanged from the validated Bottle recipe):
      - 5 x (Conv2d(k=4, s=2, p=1) -> BatchNorm2d -> LeakyReLU(0.2)): 3 -> 32 -> 64 -> 128 -> 256 -> 512 @ 7x7
      - Dual linear heads parameterizing a diagonal Gaussian posterior q_phi(z|x) = N(mu, diag(exp(logvar)))
      - Mirrored transposed-convolutional decoder back to 3 x 224 x 224 with a sigmoid output
      - Deterministic inference: the latent mean mu is decoded directly (no sampling)
    """
    def __init__(self, latent_dim: int = 128, in_channels: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.in_channels = in_channels

        # --- Convolutional Encoder (224 -> 112 -> 56 -> 28 -> 14 -> 7) ---
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Bottleneck projection layers
        self.flatten_dim = 512 * 7 * 7
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        # --- Convolutional Decoder (7 -> 14 -> 28 -> 56 -> 112 -> 224) ---
        self.decoder_input = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Normalizes output pixel intensities to [0, 1]
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + sigma * eps, eps ~ N(0, I).
        During evaluation (model.eval()) the deterministic mean mu is returned.
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_input(z)
        h = h.view(-1, 512, 7, 7)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


# Alias for backward compatibility
VAE = ConvVAE
