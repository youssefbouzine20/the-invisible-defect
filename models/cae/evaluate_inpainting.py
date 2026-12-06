"""Compare the Carpet inpainting run with the frozen scoring baselines."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import prepare_image

from .carpet_diagnosis import mean_rgb_gradient
from .export import load_checkpoint
from .inpainting import from_metadata
from .ssim_scoring import METRICS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mask_for(root, name):
    path = Path(name)
    with Image.open(root / "carpet/ground_truth" / path.parent.name / f"{path.stem}_mask.png") as source:
        return np.asarray(source.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0


def healthy_residuals(predictions):
    residuals = {"validation": [], "test": []}
    for name, (split, _, path) in predictions.items():
        if Path(name).parent.name == "good":
            residuals[split].append(float(load_map(path).mean()))
    return {split: {"images": len(values), "median_rgb_l1": median(values)}
            for split, values in residuals.items()}


@torch.inference_mode()
def diagnose(root, raw_dir, run, predictions):
    frozen = read_json(Path("models/cae/results/ssim/carpet-diagnosis.json"))
    raw_checkpoint = raw_dir / read_json(raw_dir / "run.json")["categories"]["carpet"]["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    raw_model, _ = load_checkpoint(raw_checkpoint, device)
    model, saved = load_checkpoint(run / "checkpoint.pt", device)
    masked = from_metadata(saved["metadata"], device)
    by_type = {}
    cases = {row["sample_id"] for row in frozen["examples"]}
    figure, axes = plt.subplots(3, 5, figsize=(13, 8.5), layout="constrained")
    plot_order = sorted(cases, key=lambda name: (Path(name).parent.name != "good", name))
    raw = load_predictions(raw_dir)
    for group in ("good", "color", "thread"):
        rows = []
        for row in frozen["by_defect"][group]:
            name = row["sample_id"]
            if group == "thread" and name not in cases:
                continue
            prepared = prepare_image(root / name)
            batch = torch.from_numpy(prepared).unsqueeze(0).to(device)
            restored = masked.reconstruct(model, batch)[0].cpu().numpy()
            selected = {"sample_id": name}
            defect = None if group == "good" else mask_for(root, name)
            if group == "good":
                selected.update(raw_gradient_ratio=row["reconstructed_gradient_ratio"],
                                inpainting_gradient_ratio=mean_rgb_gradient(restored) / mean_rgb_gradient(prepared))
            if group == "color":
                ring = binary_dilation(defect, iterations=8) & ~defect
                contrast = float(restored[:, defect].mean() - restored[:, ring].mean())
                selected.update(input_contrast_rgb=row["input_contrast_rgb"],
                                raw_contrast_rgb=row["reconstruction_contrast_rgb"], inpainting_contrast_rgb=contrast)
            rows.append(selected)
            if name in cases:
                regular = raw_model(batch)[0].cpu().numpy()
                render(axes[plot_order.index(name)], name, prepared, regular, restored, defect,
                       load_map(raw[name][2]), load_map(predictions[name][2]))
        by_type[group] = rows
    for axis, title in zip(axes[0], ("Input crop", "Raw CAE reconstruction", "Inpainted reconstruction",
                                    "Raw CAE residual", "Inpainting residual"), strict=True):
        axis.set_title(title)
    figure.savefig(run / "reconstructions.png", dpi=140)
    plt.close(figure)
    return by_type


def render(axes, name, image, raw, inpainted, mask, raw_map, inpainting_map):
    if mask is None:
        y, x = np.unravel_index(raw_map.argmax(), raw_map.shape)
        ys, xs = np.array([y]), np.array([x])
    else:
        ys, xs = np.nonzero(mask)
    crop = np.s_[max(0, ys.min() - 26):ys.max() + 27, max(0, xs.min() - 26):xs.max() + 27]
    for axis, rgb in zip(axes[:3], (image, raw, inpainted), strict=True):
        axis.imshow(rgb.transpose(1, 2, 0)[crop])
    scale = max(np.quantile(raw_map, 0.999), np.quantile(inpainting_map, 0.999))
    for axis, heatmap in zip(axes[3:], (raw_map, inpainting_map), strict=True):
        axis.imshow(heatmap[crop], cmap="magma", vmin=0, vmax=scale)
        if mask is not None:
            axis.contour(mask[crop], [0.5], colors="white", linewidths=0.8)
    axes[0].set_ylabel(f"{Path(name).parent.name}/{Path(name).stem}")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])


def evaluate(root, raw_dir, run):
    baseline = read_json(Path("models/cae/results/ssim/comparison.json"))["carpet"]
    raw_predictions = {name: row for name, row in load_predictions(raw_dir).items() if name.startswith("carpet/")}
    predictions = load_predictions(run)
    if {name: row[0] for name, row in predictions.items()} != {name: row[0] for name, row in raw_predictions.items()}:
        raise ValueError("Carpet image IDs and splits must match the raw baseline.")
    for name, (_, score, path) in predictions.items():
        heatmap = load_map(path)
        expected = np.partition(heatmap.ravel(), -502)[-502:].mean()
        np.testing.assert_allclose(score, expected, rtol=1e-6, atol=1e-7, err_msg=name)

    metrics = evaluate_category(root, "carpet", predictions)
    result = {
        "metrics": {**baseline, "inpainting": {metric: metrics[metric] for metric in METRICS}},
        "healthy_rgb_l1": {"raw": healthy_residuals(raw_predictions), "inpainting": healthy_residuals(predictions)},
        "diagnosis": diagnose(root, raw_dir, run, predictions),
    }
    with (run / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/cae/reference-cae16"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.root, args.raw_dir, args.run)
