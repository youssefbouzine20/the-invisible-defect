"""Export and compare the two Carpet checkpoints using the team evaluator."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_dilation

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import prepare_image

from .carpet_diagnosis import mean_rgb_gradient
from .evaluate_inpainting import healthy_residuals, mask_for, read_json, render
from .export import export, load_checkpoint
from .ssim_scoring import METRICS

RESULTS = Path("models/cae/results")
VARIANTS = ("l1", "hybrid")


@torch.inference_mode()
def diagnose(root, run, models, predictions, historical, device, *,
             variants=VARIANTS, titles=("L1 reconstruction", "Hybrid reconstruction", "L1 residual", "Hybrid residual")):
    cases = {row["sample_id"] for row in read_json(RESULTS / "ssim/carpet-diagnosis.json")["examples"]}
    plot_order = sorted(cases, key=lambda name: (Path(name).parent.name != "good", name))
    figure, axes = plt.subplots(len(cases), 5, figsize=(13, 8.5), layout="constrained")
    by_type = {"good": [], "color": []}
    for name, (split, _, _) in predictions[variants[0]].items():
        group = Path(name).parent.name
        if split != "test" or (group not in by_type and name not in cases):
            continue
        image = prepare_image(root / name)
        batch = torch.from_numpy(image).unsqueeze(0).to(device)
        restored = {key: model(batch)[0].cpu().numpy() for key, model in models.items()}
        mask = None if group == "good" else mask_for(root, name)
        if group == "good":
            gradient = mean_rgb_gradient(image)
            by_type[group].append({"sample_id": name, **{
                key: mean_rgb_gradient(value) / gradient for key, value in restored.items()
            }})
        elif group == "color":
            ring = binary_dilation(mask, iterations=8) & ~mask
            by_type[group].append({"sample_id": name, **{
                key: float(value[:, mask].mean() - value[:, ring].mean())
                for key, value in {"input": image, **restored}.items()
            }})
        if name in cases:
            render(axes[plot_order.index(name)], name, image, restored[variants[0]], restored[variants[1]], mask,
                   load_map(predictions[variants[0]][name][2]), load_map(predictions[variants[1]][name][2]))
    for axis, title in zip(axes[0], ("Input crop", *titles), strict=True):
        axis.set_title(title)
    figure.savefig(run / "reconstructions.png", dpi=140)
    plt.close(figure)
    for group, rows in by_type.items():
        old_rows = {row["sample_id"]: row for row in historical[group]}
        if old_rows.keys() != {row["sample_id"] for row in rows}:
            raise ValueError(f"Historical Carpet {group} diagnosis uses different images.")
        suffix = "gradient_ratio" if group == "good" else "contrast_rgb"
        for row in rows:
            for key in ("raw", "inpainting"):
                row[key] = old_rows[row["sample_id"]][f"{key}_{suffix}"]
    summary = {}
    for key in ("raw", "inpainting", *variants):
        fractions = [row[key] / row["input"] for row in by_type["color"]]
        summary[key] = {
            "median_healthy_gradient_ratio": median(row[key] for row in by_type["good"]),
            "median_color_contrast_ratio": median(abs(value) for value in fractions),
            "color_direction_retained": sum(value > 0 for value in fractions),
        }
    return {"samples": by_type, "summary": summary}


def evaluate(root, run, device):
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    prior = read_json(RESULTS / "inpainting/comparison.json")
    result = {"exploratory": True, "metrics": prior["metrics"], "healthy_rgb_l1": prior["healthy_rgb_l1"]}
    predictions = {}
    for key in VARIANTS:
        directory = run / key
        if not directory.exists():
            export(root, run / f"{key}.pt", directory, device)
        if (directory / "checkpoint.pt").read_bytes() != (run / f"{key}.pt").read_bytes():
            raise ValueError(f"{key} export and source checkpoint differ.")
        predictions[key] = load_predictions(directory)
        for name, (_, score, path) in predictions[key].items():
            flat = load_map(path).ravel()
            np.testing.assert_allclose(score, np.partition(flat, -502)[-502:].mean(),
                                       rtol=1e-6, atol=1e-7, err_msg=name)
        measured = evaluate_category(root, "carpet", predictions[key])
        result["metrics"][key] = {metric: measured[metric] for metric in METRICS}
        result["healthy_rgb_l1"][key] = healthy_residuals(predictions[key])
        print(f"Evaluated {key} on {measured['test_count']} Carpet test images.", flush=True)
    models = {key: load_checkpoint(run / f"{key}.pt", device)[0] for key in VARIANTS}
    result["diagnosis"] = diagnose(root, run, models, predictions, prior["diagnosis"], device)
    with (run / "comparison.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result["metrics"][key] for key in VARIANTS}, indent=2), flush=True)


def benchmark_pair(root, run, device):
    benchmarks = read_json(RESULTS / "inpainting/benchmarks.json")
    for key in VARIANTS:
        output = run / f"{key}-benchmark.json"
        if not output.exists():
            subprocess.run([
                sys.executable, "-m", "models.cae.benchmark", "--device", str(device), "--root", str(root),
                "--checkpoint", str(run / f"{key}.pt"), "--output", str(output), "--reconstruction-tf32",
            ], check=True)
        benchmarks[key] = read_json(output)
    with (run / "benchmarks.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(benchmarks, indent=2, allow_nan=False) + "\n")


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
        benchmark_pair(args.root, args.run, device)
