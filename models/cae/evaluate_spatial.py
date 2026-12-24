"""Evaluate the spatial CAE against the frozen matched Carpet L1 control."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch

from data_tools.evaluate import evaluate_category, load_map, load_predictions

from .evaluate_inpainting import healthy_residuals, read_json
from .evaluate_structural import diagnose
from .export import export, load_checkpoint
from .split_manifest import require_split
from .ssim_scoring import METRICS
from .train import load_split

RESULTS = Path("models/cae/results")


def gradient_alignment(image, restored):
    result = {}
    for name, axis in (("horizontal", 2), ("vertical", 1)):
        original = np.diff(image.astype(np.float64), axis=axis).ravel()
        reconstructed = np.diff(restored.astype(np.float64), axis=axis).ravel()
        denominator = np.linalg.norm(original) * np.linalg.norm(reconstructed)
        result[name] = {
            "cosine": float(np.dot(original, reconstructed) / denominator) if denominator else 0.0,
            "gradient_mae": float(np.abs(original - reconstructed).mean()),
        }
    return result


@torch.inference_mode()
def evaluate(root, run, device):
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    control_checkpoint = RESULTS / "structural/l1.pt"
    control, control_saved = load_checkpoint(control_checkpoint, device)
    spatial, saved = load_checkpoint(run / "spatial.pt", device)
    for run_state in (control_saved, saved):
        require_split(Path("splits/carpet.json"), run_state["metadata"]["split_sha256"])
    for key in ("settings", "checkpoint_selection"):
        if saved["metadata"][key] != control_saved["metadata"][key]:
            raise ValueError(f"Training recipe differs for {key}.")
    prior = read_json(RESULTS / "structural/comparison.json")
    predictions = {}
    for key, checkpoint in (("l1", control_checkpoint), ("spatial", run / "spatial.pt")):
        destination = run / key
        if not destination.exists():
            export(root, checkpoint, destination, device)
        if (destination / "checkpoint.pt").read_bytes() != checkpoint.read_bytes():
            raise ValueError(f"Checkpoint differs for {key}.")
        predictions[key] = load_predictions(destination)
        for name, (_, score, path) in predictions[key].items():
            flat = load_map(path).ravel()
            np.testing.assert_allclose(score, np.partition(flat, -502)[-502:].mean(),
                                       atol=1e-7, rtol=1e-6, err_msg=name)
    if {k: v[0] for k, v in predictions["l1"].items()} != {k: v[0] for k, v in predictions["spatial"].items()}:
        raise ValueError("Prediction splits differ.")
    metrics = evaluate_category(root, "carpet", predictions["spatial"])
    prior["metrics"]["spatial"] = {key: metrics[key] for key in METRICS}
    control_metrics = evaluate_category(root, "carpet", predictions["l1"])
    for metric in METRICS:
        np.testing.assert_allclose(control_metrics[metric], prior["metrics"]["l1"][metric], atol=1e-6, rtol=1e-5)
    prior["healthy_rgb_l1"]["spatial"] = healthy_residuals(predictions["spatial"])
    models = {"l1": control, "spatial": spatial}
    prior["diagnosis"] = diagnose(root, run, models, predictions,
        read_json(RESULTS / "inpainting/comparison.json")["diagnosis"], device,
        variants=("l1", "spatial"),
        titles=("L1 control reconstruction", "Spatial reconstruction", "Control residual", "Spatial residual"))
    ids, validation = load_split(root, "carpet", "validation")
    alignment = {key: [] for key in models}
    for name, image in zip(ids, validation, strict=True):
        batch = image.unsqueeze(0).to(device)
        for key, model in models.items():
            restored = model(batch)[0].cpu().numpy()
            alignment[key].append({"sample_id": name, **gradient_alignment(image.numpy(), restored)})
    prior["validation_gradient_alignment"] = {
        key: {"images": len(rows), "samples": rows, "median": {
            axis: {metric: median(row[axis][metric] for row in rows) for metric in ("cosine", "gradient_mae")}
            for axis in ("horizontal", "vertical")
        }} for key, rows in alignment.items()
    }
    with (run / "comparison.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(prior, indent=2, allow_nan=False) + "\n")
    print(json.dumps(prior["metrics"], indent=2), flush=True)


def benchmark(root, run, device):
    for key, checkpoint in (("l1", RESULTS / "structural/l1.pt"), ("spatial", run / "spatial.pt")):
        output = run / f"{key}-benchmark.json"
        if not output.exists():
            subprocess.run([sys.executable, "-m", "models.cae.benchmark", "--device", str(device),
                "--root", str(root), "--checkpoint", str(checkpoint), "--output", str(output),
                "--reconstruction-tf32"], check=True)
    with (run / "benchmarks.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({key: read_json(run / f"{key}-benchmark.json") for key in ("l1", "spatial")},
                               indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device = torch.device(args.device)
    if not (args.run / "comparison.json").exists():
        evaluate(args.root, args.run, device)
    if not (args.run / "benchmarks.json").exists():
        benchmark(args.root, args.run, device)
