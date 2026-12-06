"""Detection and localization rules for the frozen CAE residuals."""

import torch

from .coarse_scoring import coarse_rgb_map, pooling
from .normal_error import adjusted_prediction_torch


def precise_coarse_rgb_map(residual, kernel):
    # The frozen coarse export disabled TF32 independently of reconstruction.
    if residual.is_cuda:
        with torch.backends.cudnn.flags(allow_tf32=False):
            return coarse_rgb_map(residual, kernel)
    return coarse_rgb_map(residual, kernel)


def dual_prediction(residual, kernel, median, scale):
    """Return the adjusted image score and the ungated coarse heatmap for one image."""
    score, _ = adjusted_prediction_torch(residual[0], median, scale)
    return score, precise_coarse_rgb_map(residual, kernel)


def fine_coarse_prediction(residual, coarse):
    """Average the aligned maps and pool the resulting map for image ranking."""
    heatmap = 0.5 * residual + 0.5 * coarse
    return pooling(heatmap), heatmap
