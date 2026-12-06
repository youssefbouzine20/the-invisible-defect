"""Illustrate extreme Carpet rankings and measure defect coverage by type."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation
from sklearn.metrics import average_precision_score

from data_tools.evaluate import load_map, load_predictions
from data_tools.preparation import prepare_image

from .export import load_checkpoint
from .normal_error import top_pixels


@torch.inference_mode()
def diagnose(root, raw_dir, adjusted_dir, output):
    manifest = json.loads((raw_dir / "run.json").read_text(encoding="utf-8"))
    raw = load_predictions(raw_dir)
    adjusted = load_predictions(adjusted_dir)
    cases = sorted((score, name) for name, (split, score, _) in adjusted.items()
                   if name.startswith("carpet/") and split == "test")
    healthy = [(score, name) for score, name in cases if Path(name).parent.name == "good"]
    defective = [(score, name) for score, name in cases if Path(name).parent.name != "good"]
    chosen = [healthy[-1][1], defective[0][1], defective[-1][1]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    model, _ = load_checkpoint(raw_dir / manifest["categories"]["carpet"]["checkpoint"], device)
    fig, axes = plt.subplots(3, 5, figsize=(13, 8.5), layout="constrained")
    groups = {}
    illustrations = []
    for score, name in cases:
        path = Path(name)
        defect = path.parent.name
        raw_map = load_map(raw[name][2])
        adjusted_map = load_map(adjusted[name][2])
        mask = np.zeros(raw_map.shape, dtype=bool)
        if defect != "good":
            with Image.open(root / "carpet/ground_truth" / defect / f"{path.stem}_mask.png") as image:
                mask = np.asarray(image.convert("L").resize(raw_map.shape[::-1], Image.Resampling.NEAREST)) > 0

        row = {"sample_id": name, "score": score, "mask_pixels_224": int(mask.sum()),
               "healthy_scores_below": sum(normal_score < score for normal_score, _ in healthy)}
        for label, heatmap in (("raw", raw_map), ("adjusted", adjusted_map)):
            indices = top_pixels(heatmap)
            row[f"{label}_top_in_mask"] = int(mask.ravel()[indices].sum())
            row[f"{label}_pixel_ap_224"] = float(average_precision_score(mask.ravel(), heatmap.ravel())) if mask.any() else None
        if defect in {"good", "color"} or name in chosen:
            pixels = prepare_image(root / name)
            restored = model(torch.from_numpy(pixels).unsqueeze(0).to(device))[0].cpu().numpy()
            if defect == "good":
                row["reconstructed_gradient_ratio"] = mean_rgb_gradient(restored) / mean_rgb_gradient(pixels)
            if defect == "color" and mask.any():
                ring = binary_dilation(mask, iterations=8) & ~mask
                if ring.any():
                    for label, rgb in (("input", pixels), ("reconstruction", restored)):
                        row[f"{label}_contrast_rgb"] = float(rgb[:, mask].mean() - rgb[:, ring].mean())
        groups.setdefault(defect, []).append(row)
        if name in chosen:
            illustrations.append(row)
            render_case(axes[chosen.index(name)], root / name, pixels, restored, mask, raw_map, adjusted_map, row)

    for ax, title in zip(axes[0], ("Native crop", "224 × 224 input crop", "Reconstruction crop",
                                   "Raw error map", "Adjusted error map"), strict=True):
        ax.set_title(title)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "carpet-diagnosis.png", dpi=140)
    plt.close(fig)
    (output / "carpet-diagnosis.json").write_text(
        json.dumps({"healthy_images": len(healthy), "examples": illustrations, "by_defect": groups}, indent=2) + "\n",
        encoding="utf-8",
    )


def mean_rgb_gradient(rgb):
    return float((np.abs(np.diff(rgb, axis=1)).mean() + np.abs(np.diff(rgb, axis=2)).mean()) / 2)


def render_case(axes, path, pixels, restored, mask, raw, adjusted, row):
    height, width = mask.shape
    if mask.any():
        ys, xs = np.nonzero(mask)
    else:
        y, x = np.unravel_index(adjusted.argmax(), adjusted.shape)
        ys, xs = np.array([y]), np.array([x])
    x0, x1 = max(0, xs.min() - 26), min(width, xs.max() + 27)
    y0, y1 = max(0, ys.min() - 26), min(height, ys.max() + 27)
    crop = np.s_[y0:y1, x0:x1]
    with Image.open(path) as native:
        w, h = native.size
        region = (round(x0 * w / width), round(y0 * h / height), round(x1 * w / width), round(y1 * h / height))
        axes[0].imshow(native.convert("RGB").crop(region))
    axes[1].imshow(pixels.transpose(1, 2, 0)[crop])
    axes[2].imshow(restored.transpose(1, 2, 0)[crop])
    for ax, heatmap in zip(axes[3:], (raw, adjusted), strict=True):
        ax.imshow(heatmap[crop], cmap="magma", vmin=0, vmax=np.quantile(heatmap, 0.999))
        if mask[crop].any():
            ax.contour(mask[crop], [0.5], colors="#ffffff", linewidths=0.8)
        y, x = np.unravel_index(top_pixels(heatmap), heatmap.shape)
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        ax.scatter(x[inside] - x0, y[inside] - y0, s=2, c="#4ce7ef", alpha=0.65, linewidths=0)
    axes[0].set_ylabel(f"{path.parent.name}/{path.stem}\nAdjusted score {row['score']:.2f}", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/cae/reference-cae16"))
    parser.add_argument("--adjusted-dir", type=Path, default=Path("outputs/cae/adjusted-cae16"))
    parser.add_argument("--output", type=Path, default=Path("models/cae/results/ssim"))
    args = parser.parse_args()
    diagnose(args.root, args.raw_dir, args.adjusted_dir, args.output)
