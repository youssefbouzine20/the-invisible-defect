import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


def _gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def create_window(window_size: int, channel: int, sigma: float = 1.5) -> torch.Tensor:
    _1D_window = _gaussian_window(window_size, sigma).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    return_map: bool = False
) -> torch.Tensor:
    """
    Differentiable Structural Similarity Index (SSIM) between two [0, 1] image tensors.
    SSIM evaluates luminance, contrast, and structure independently, which dampens
    sensitivity to uniform illumination / specular highlights while preserving the
    response to genuine structural surface defects.
    """
    channel = img1.size(1)
    window = create_window(window_size, channel, sigma).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if return_map:
        return ssim_map
    return ssim_map.mean()


class SurfaceGradientLoss(nn.Module):
    """
    Fixed 2D Sobel surface-gradient discrepancy. Cracks, indentation, and glass chips
    change local surface normals, i.e. high-frequency spatial gradients.
    """
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x: torch.Tensor, recon_x: torch.Tensor) -> torch.Tensor:
        gray_x = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        gray_recon = 0.2989 * recon_x[:, 0:1] + 0.5870 * recon_x[:, 1:2] + 0.1140 * recon_x[:, 2:3]

        gx_orig = F.conv2d(gray_x, self.sobel_x, padding=1)
        gy_orig = F.conv2d(gray_x, self.sobel_y, padding=1)
        gx_recon = F.conv2d(gray_recon, self.sobel_x, padding=1)
        gy_recon = F.conv2d(gray_recon, self.sobel_y, padding=1)

        return F.l1_loss(gx_orig, gx_recon) + F.l1_loss(gy_orig, gy_recon)


class LightingAwareVAELoss(nn.Module):
    """
    Composite ConvVAE objective (structural ELBO):
      1. L1 pixel residual (robust reconstruction fidelity)
      2. (1 - SSIM) structural dissimilarity
      3. 0.5 x Sobel surface gradient loss
      4. beta(t) x KL(q_phi(z|x) || N(0, I)) with monotonic annealing
    """
    def __init__(
        self,
        alpha_l1: float = 1.0,
        beta_ssim: float = 1.0,
        gamma_grad: float = 0.5,
        kl_weight: float = 0.0003
    ):
        super().__init__()
        self.alpha_l1 = alpha_l1
        self.beta_ssim = beta_ssim
        self.gamma_grad = gamma_grad
        self.kl_weight = kl_weight
        self.grad_loss_fn = SurfaceGradientLoss()

    def forward(
        self,
        recon_x: torch.Tensor,
        x: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l1_loss = F.l1_loss(recon_x, x)

        ssim_val = ssim(recon_x, x)
        loss_ssim = 1.0 - ssim_val

        loss_grad = self.grad_loss_fn(x, recon_x)

        # D_KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

        total_loss = (
            self.alpha_l1 * l1_loss +
            self.beta_ssim * loss_ssim +
            self.gamma_grad * loss_grad +
            self.kl_weight * kl_div
        )

        metrics = {
            "loss_total": total_loss.item(),
            "loss_l1": l1_loss.item(),
            "loss_ssim": loss_ssim.item(),
            "loss_grad": loss_grad.item(),
            "kl_div": kl_div.item(),
        }
        return total_loss, metrics
