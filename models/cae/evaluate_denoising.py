"""Probe synthetic changes and evaluate frozen spatial CAE checkpoints."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import prepare_image

from .evaluate_inpainting import healthy_residuals, read_json, render
from .export import export, load_checkpoint
from .split_manifest import require_split
from .model import reconstruction_scores
from .ssim_scoring import METRICS
from .train import load_split
from .train_denoising import CATEGORIES, TextureCorruption

VARIANTS = ("control", "denoising")
VALIDATION_SEEDS = {"color": 8101, "shift": 8102, "scratch": 8103}
CARPET_CONTROL = Path("models/cae/results/spatial/spatial.pt")


def checkpoint_for(run, category, variant):
    if (category, variant) == ("carpet", "control"):
        return CARPET_CONTROL
    return run / f"{category}-{variant}.pt"


def model_grid_mask(root, name):
    path = Path(name)
    mask_path = root / path.parts[0] / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
    with Image.open(mask_path) as source:
        return np.asarray(source.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0


def real_residuals(root, predictions):
    groups = defaultdict(list)
    for sample, (split, score, path) in predictions.items():
        if split != "test":
            continue
        group = Path(sample).parent.name
        overlap = None
        if group != "good":
            mask = model_grid_mask(root, sample).ravel()
            highest = np.argpartition(load_map(path).ravel(), -502)[-502:]
            overlap = float(mask[highest].mean())
        groups[group].append((score, overlap))
    return {group: {
        "images": len(values), "median_score": median(score for score, _ in values),
        "median_top_residual_overlap": median(overlap for _, overlap in values) if group != "good" else None,
        "zero_overlap": sum(overlap == 0 for _, overlap in values) if group != "good" else None,
    } for group, values in sorted(groups.items())}


@torch.inference_mode()
def probe(root, category, models, device):
    ids, images = load_split(root, category, "validation")
    results = {}
    for family, seed in VALIDATION_SEEDS.items():
        transform = TextureCorruption(seed, device)
        rows = {variant: [] for variant in models}
        for name, image in zip(ids, images, strict=True):
            clean = image.unsqueeze(0).to(device)
            altered, masks = transform(clean, family)
            mask = masks[0]
            injected = (altered - clean)[0, :, mask]
            energy = injected.square().sum().item()
            if energy == 0:
                continue
            for variant, model in models.items():
                clean_rec, altered_rec = model(torch.cat((clean, altered))).split(1)
                clean_score, clean_map = reconstruction_scores(clean, clean_rec)
                score, heat = reconstruction_scores(altered, altered_rec)
                restored_change = (altered_rec - clean_rec)[0, :, mask]
                highest = heat.flatten().topk(502).indices
                rows[variant].append({
                    "sample_id": name,
                    "score_change": (score - clean_score).item(),
                    "copy_fraction": (restored_change * injected).sum().item() / energy,
                    "top_residual_overlap": mask.flatten()[highest].float().mean().item(),
                    "outside_residual": heat[0, ~mask].mean().item(),
                    "outside_residual_change": (heat - clean_map)[0, ~mask].mean().item(),
                })
        results[family] = {variant: {
            "count": len(values), "score_increased": sum(row["score_change"] > 0 for row in values),
            "median": {key: median(row[key] for row in values) for key in (
                "score_change", "copy_fraction", "top_residual_overlap", "outside_residual", "outside_residual_change",
            )},
            "samples": values,
        } for variant, values in rows.items()}
    return results


@torch.inference_mode()
def plot_examples(root, run, examples, device):
    figure, axes = plt.subplots(len(examples), 5, figsize=(13, 6), layout="constrained")
    for row, (sample, models, predictions) in zip(axes, examples, strict=True):
        name = Path(sample)
        image = prepare_image(root / sample)
        batch = torch.from_numpy(image).unsqueeze(0).to(device)
        restored = [model(batch)[0].cpu().numpy() for model in models.values()]
        mask = model_grid_mask(root, sample)
        maps = [load_map(predictions[variant][sample][2]) for variant in VARIANTS]
        render(row, sample, image, *restored, mask, *maps)
        row[0].set_ylabel(f"{name.parts[0]}\n{name.parent.name}/{name.stem}")
    for axis, title in zip(axes[0], ("Input", "Control reconstruction", "Denoised reconstruction",
                                    "Control residual", "Denoising residual"), strict=True):
        axis.set_title(title)
    figure.savefig(run / "examples.png", dpi=135)
    plt.close(figure)


def evaluate(root, run, device):
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    historical = read_json(Path("models/cae/results/ssim/comparison.json"))
    comparison = {}
    examples = []
    for category in CATEGORIES:
        models, metadata, predictions = {}, {}, {}
        metrics = {name: historical[category][name] for name in ("raw", "adjusted")}
        healthy, real = {}, {}
        for variant in VARIANTS:
            checkpoint = checkpoint_for(run, category, variant)
            models[variant], saved = load_checkpoint(checkpoint, device)
            metadata[variant] = saved["metadata"]
            require_split(Path("splits") / f"{category}.json", saved["metadata"]["split_sha256"])
        for field in ("settings", "category", "checkpoint_selection", "architecture"):
            if metadata["control"][field] != metadata["denoising"][field]:
                raise ValueError(f"Control and denoising recipes differ for {category} {field}.")
        synthetic = probe(root, category, models, device)
        print(f"Finished all three paired validation probes for {category}.", flush=True)
        for variant in VARIANTS:
            checkpoint = checkpoint_for(run, category, variant)
            folder = run / f"{category}-{variant}"
            if not folder.exists():
                export(root, checkpoint, folder, device)
            if (folder / "checkpoint.pt").read_bytes() != checkpoint.read_bytes():
                raise ValueError(f"Checkpoint and export differ for {category} {variant}.")
            predictions[variant] = load_predictions(folder)
            for name, (_, score, path) in predictions[variant].items():
                flat = load_map(path).ravel()
                np.testing.assert_allclose(score, np.partition(flat, -502)[-502:].mean(),
                                           rtol=1e-6, atol=1e-7, err_msg=name)
            measured = evaluate_category(root, category, predictions[variant])
            metrics[variant] = {key: measured[key] for key in METRICS}
            healthy[variant] = healthy_residuals(predictions[variant])
            real[variant] = real_residuals(root, predictions[variant])
            print(f"Evaluated {category} {variant} on {measured['test_count']} real test images.", flush=True)
        comparison[category] = {
            "metrics": metrics, "healthy_rgb_l1": healthy, "synthetic": synthetic, "real_residuals": real,
        }
        # Choose by image ID, independently of the measured metrics.
        sample = min(name for name, row in predictions["control"].items()
                     if row[0] == "test" and Path(name).parent.name != "good")
        examples.append((sample, models, predictions))
    plot_examples(root, run, examples, device)
    with (run / "comparison.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(comparison, indent=2, allow_nan=False) + "\n")


def benchmark(root, run, device):
    timings = {}
    for category in CATEGORIES:
        timings[category] = {}
        for variant in VARIANTS:
            output = run / f"{category}-{variant}-benchmark.json"
            if not output.exists():
                subprocess.run([sys.executable, "-m", "models.cae.benchmark", "--device", str(device),
                    "--root", str(root), "--checkpoint", str(checkpoint_for(run, category, variant)),
                    "--output", str(output), "--reconstruction-tf32"], check=True)
            timings[category][variant] = read_json(output)
    with (run / "benchmarks.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(timings, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device = torch.device(args.device)
    if not (args.run / "comparison.json").exists():
        evaluate(args.root, args.run, device)
    if not (args.run / "benchmarks.json").exists():
        benchmark(args.root, args.run, device)
