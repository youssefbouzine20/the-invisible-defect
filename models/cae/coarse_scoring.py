"""Shared eight-pixel spatial averaging for RGB reconstruction errors."""

import torch
from torch.nn import functional as F


def upsample_grid(grid):
    """Interpolate centers at coordinates 0, 8, ..., 216."""
    interior = F.interpolate(grid[:, None], size=(217, 217), mode="bilinear", align_corners=True)
    return F.pad(interior, (0, 7, 0, 7), mode="replicate")[:, 0]


def coarse_rgb_kernel(device):
    weights = torch.ones(9, device=device, dtype=torch.float32)
    weights[[0, 8]] = 0.5
    return torch.outer(weights / 8, weights / 8)[None, None]


def coarse_rgb_map(residual, kernel):
    grid = F.conv2d(F.pad(residual[:, None], (4, 4, 4, 4), mode="replicate"), kernel, stride=8)
    return upsample_grid(grid[:, 0])


def pooling(heatmaps):
    return heatmaps.flatten(1).topk(502, dim=1).values.mean(dim=1)
