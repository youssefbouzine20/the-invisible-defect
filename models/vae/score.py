import numpy as np
import torch
import torch.nn.functional as F

try:
    from .losses.ssim_loss import ssim
except ImportError:
    from losses.ssim_loss import ssim


def compute_anomaly_map(orig: torch.Tensor, recon: torch.Tensor, sigma: float = 2.0) -> np.ndarray:
    """
    Multi-cue reconstruction anomaly map (224 x 224 float32):
        0.4 * |x - x_hat|  +  0.4 * (1 - SSIM)  +  0.2 * |Sobel(x) - Sobel(x_hat)|
    followed by a 15 x 15 Gaussian blur (sigma) to suppress sensor noise while
    preserving localized fracture boundaries.
    """
    with torch.no_grad():
        l1_diff = torch.mean(torch.abs(orig - recon), dim=1, keepdim=True)
        ssim_map = ssim(orig, recon, return_map=True)
        ssim_diff = torch.mean(1.0 - ssim_map, dim=1, keepdim=True)

        gray_o = 0.2989 * orig[:, 0:1] + 0.5870 * orig[:, 1:2] + 0.1140 * orig[:, 2:3]
        gray_r = 0.2989 * recon[:, 0:1] + 0.5870 * recon[:, 1:2] + 0.1140 * recon[:, 2:3]
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=orig.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=orig.device).view(1, 1, 3, 3)
        grad_diff = (
            torch.abs(F.conv2d(gray_o, sobel_x, padding=1) - F.conv2d(gray_r, sobel_x, padding=1)) +
            torch.abs(F.conv2d(gray_o, sobel_y, padding=1) - F.conv2d(gray_r, sobel_y, padding=1))
        )

        combined = 0.4 * l1_diff + 0.4 * ssim_diff + 0.2 * grad_diff

        kernel_size = 15
        coords = torch.arange(kernel_size, dtype=torch.float32, device=orig.device) - kernel_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = (g.unsqueeze(1) * g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

        smoothed = F.conv2d(combined, window, padding=kernel_size // 2)
        heatmap = smoothed.squeeze().cpu().numpy().astype(np.float32)

    return np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)


def percentile_score(heatmap: np.ndarray, percentile: float = 99.5) -> float:
    """Pure reconstruction image score = upper-tail percentile of the anomaly map."""
    return float(np.percentile(heatmap, percentile))


def top_tail_mean(heatmap: np.ndarray, fraction: float = 0.01) -> float:
    """T(M): mean of the largest ceil(fraction * H * W) pixels (top-tail pooling)."""
    flat = heatmap.ravel()
    k = max(1, int(np.ceil(fraction * flat.size)))
    k = min(k, flat.size)
    return float(np.sort(flat)[-k:].mean())


class LocationReference:
    """
    Location-specific nominal reference. Fits a per-pixel median ``m(p)``
    and median absolute deviation ``d(p)`` from the healthy fitting images, then
    normalizes a raw residual map:

        A(p) = max(R(p) - m(p), 0) / max(1.4826 * d(p), floor)
    """

    def __init__(self, median: np.ndarray, mad: np.ndarray, floor: float = 0.01):
        self.median = median.astype(np.float32)
        self.mad = mad.astype(np.float32)
        self.floor = floor

    @classmethod
    def fit(cls, residual_maps: np.ndarray, floor: float = 0.01) -> "LocationReference":
        stacked = np.stack([m.astype(np.float32) for m in residual_maps], axis=0)  # (N, H, W)
        median = np.median(stacked, axis=0)
        mad = np.median(np.abs(stacked - median[None]), axis=0)
        return cls(median, mad, floor)

    def adjust(self, residual_map: np.ndarray) -> np.ndarray:
        denom = np.maximum(1.4826 * self.mad, self.floor)
        return np.maximum(residual_map - self.median, 0.0) / denom

    def adjusted_score(self, residual_map: np.ndarray, fraction: float = 0.01) -> float:
        return top_tail_mean(self.adjust(residual_map), fraction)
