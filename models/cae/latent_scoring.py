"""Compare frozen latent distances with full-resolution and coarse RGB residuals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import category_image_ids, prepare_image

from .evaluate_denoising import VALIDATION_SEEDS, model_grid_mask, real_residuals
from .export import load_checkpoint
from .model import reconstruction_error
from .ssim_scoring import METRICS
from .train_denoising import CATEGORIES, TextureCorruption

METHODS = ("rgb", "coarse_rgb", "latent")
CHECKPOINTS = Path("models/cae/results/denoising")


def upsample_grid(grid):
    """Interpolate centers at coordinates 0, 8, ..., 216."""
    interior = F.interpolate(grid[:, None], size=(217, 217), mode="bilinear", align_corners=True)
    return F.pad(interior, (0, 7, 0, 7), mode="replicate")[:, 0]


def coarse_rgb_map(residual, kernel):
    grid = F.conv2d(F.pad(residual[:, None], (4, 4, 4, 4), mode="replicate"), kernel, stride=8)
    return upsample_grid(grid[:, 0])


def pooling(heatmaps):
    return heatmaps.flatten(1).topk(502, dim=1).values.mean(dim=1)


def gaussian(vectors):
    vectors = vectors.reshape(-1, 4).to(device="cpu", dtype=torch.float64)
    mean = vectors.mean(dim=0)
    covariance = torch.cov(vectors.T)
    variance = covariance.trace() / 4
    regularized = 0.95 * covariance + (0.05 * variance + max(1e-12, 1e-6 * variance.item())) * torch.eye(4)
    whitening = torch.linalg.solve_triangular(torch.linalg.cholesky(regularized), torch.eye(4, dtype=mean.dtype),
                                              upper=False)
    return mean, regularized, whitening


def latent_map(encoded, mean, whitening):
    centered = encoded.movedim(1, -1) - mean
    return upsample_grid(torch.linalg.vector_norm(centered @ whitening.T, dim=-1))


def paired_auc_interval(labels, control, candidate):
    def concordance(scores):
        difference = np.subtract.outer(scores[labels], scores[~labels])
        return (difference > 0).astype(float) + 0.5 * (difference == 0)

    delta = concordance(candidate) - concordance(control)
    rng = np.random.default_rng(42)
    positive, negative = delta.shape
    draws = [
        delta[np.ix_(rng.integers(positive, size=positive), rng.integers(negative, size=negative))].mean()
        for _ in range(5000)
    ]
    return {"delta": float(delta.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


@torch.inference_mode()
def run_category(root, run, category, device, saved_rgb):
    checkpoint = CHECKPOINTS / f"{category}-denoising.pt"
    model, saved = load_checkpoint(checkpoint, device)
    manifest = Path(f"splits/{category}.json")
    split_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if split_digest != saved["metadata"]["split_sha256"]:
        raise ValueError(f"Healthy splits differ for {category}.")
    ids = {split: category_image_ids(root, manifest, category, split) for split in ("train", "validation", "test")}

    def prepare(name):
        return torch.from_numpy(prepare_image(root / name)).unsqueeze(0)

    train_vectors = [model.encoder(prepare(name).to(device)).movedim(1, -1).cpu() for name in ids["train"]]
    mean, covariance, whitening = gaussian(torch.cat(train_vectors))
    parameters = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "split_sha256": split_digest, "training_images": len(ids["train"]), "vectors": 784 * len(ids["train"]),
        "mean": mean.tolist(), "regularized_covariance": covariance.tolist(), "whitening": whitening.tolist(),
        "condition_number": torch.linalg.cond(covariance).item(),
    }
    mean, whitening = (tensor.to(device, dtype=torch.float32) for tensor in (mean, whitening))
    weights = torch.ones(9, device=device)
    weights[[0, 8]] = 0.5
    kernel = torch.outer(weights / 8, weights / 8)[None, None]

    def score_map(image, method):
        encoded = model.encoder(image)
        if method == "latent":
            return latent_map(encoded, mean, whitening)
        residual = reconstruction_error(image, model.decoder(encoded))
        return coarse_rgb_map(residual, kernel) if method == "coarse_rgb" else residual

    archive = saved_rgb / f"{category}-denoising" if saved_rgb else None
    archived = {}
    if archive is not None:
        if (archive / "checkpoint.pt").read_bytes() != checkpoint.read_bytes():
            raise ValueError(f"Archived RGB checkpoint differs for {category}.")
        archived = load_predictions(archive)

    def maps_for(name, image):
        if name in archived:
            archived_map = torch.from_numpy(load_map(archived[name][2]))[None].to(device)
            return (archived_map, coarse_rgb_map(archived_map, kernel), score_map(image, "latent"))
        residual = score_map(image, "rgb")
        return (residual, coarse_rgb_map(residual, kernel), score_map(image, "latent"))

    edge = torch.ones((224, 224), dtype=torch.bool, device=device)
    edge[8:-8, 8:-8] = False
    diagnostics = {method: [] for method in METHODS}
    probes = {}
    for family, seed in VALIDATION_SEEDS.items():
        transform = TextureCorruption(seed, device)
        rows = {method: [] for method in METHODS}
        for name in ids["validation"]:
            clean = prepare(name).to(device)
            altered, mask = transform(clean, family)
            base_maps = maps_for(name, clean)
            for method, base in zip(METHODS, base_maps, strict=True):
                if family == "color":
                    diagnostics[method].append((base[:, edge].mean() / base[:, ~edge].mean()).item())
                heat = score_map(altered, method)
                highest = heat.flatten().topk(502).indices
                rows[method].append(((pooling(heat) - pooling(base)).item(),
                                     mask.flatten()[highest].float().mean().item()))
        probes[family] = {method: {
            "images": len(values), "score_increased": sum(delta > 0 for delta, _ in values),
            "median_overlap": float(np.median([overlap for _, overlap in values])),
        } for method, values in rows.items()}
    print(f"{category}: fitted healthy latent statistics and completed validation probes.", flush=True)

    predictions = {}
    for method in METHODS:
        folder = run / category / method
        folder.mkdir(parents=True)
        predictions[method] = {}
    for split in ("validation", "test"):
        for name in ids[split]:
            heatmaps = maps_for(name, prepare(name).to(device))
            for method, heat in zip(METHODS, heatmaps, strict=True):
                folder = run / category / method
                relative = Path("maps") / Path(name).with_suffix(".npy")
                path = folder / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                score = pooling(heat).item()
                if method == "rgb" and name in archived:
                    if not np.isclose(score, archived[name][1], atol=1e-7, rtol=1e-6):
                        raise ValueError(f"Archived RGB score disagrees with its map for {name}.")
                    score = archived[name][1]
                np.save(path, heat[0].cpu().numpy())
                predictions[method][name] = (split, score, path)
    metrics, groups, timings = {}, {}, {}
    inputs = [prepare(name) for name in ids["test"]]
    warmups = [prepare(name) for name in ids["validation"][:10]]
    labels = np.array([Path(name).parent.name != "good" for name in ids["test"]])
    test_scores = {}
    for method, rows in predictions.items():
        folder = run / category / method
        with (folder / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "split", "anomaly_score", "map_path"))
            writer.writerows((name, split, score, path.relative_to(folder).as_posix())
                             for name, (split, score, path) in rows.items())
        measured = evaluate_category(root, category, rows)
        metrics[method] = {key: measured[key] for key in METRICS}
        groups[method] = real_residuals(root, rows)
        test_scores[method] = np.array([rows[name][1] for name in ids["test"]])
        for group, entry in groups[method].items():
            if group != "good":
                subset = np.array([Path(name).parent.name in ("good", group) for name in ids["test"]])
                entry["image_auroc_vs_good"] = float(roc_auc_score(labels[subset], test_scores[method][subset]))

        def timed_forward(image, method=method):
            heat = score_map(image.to(device), method)
            return pooling(heat).cpu(), heat.cpu()

        for image in warmups:
            timed_forward(image)
        elapsed = []
        for _ in range(3):
            for image in inputs:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                timed_forward(image)
                elapsed.append((perf_counter() - start) * 1000)
        timings[method] = {"median_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)),
                           "warmups": len(warmups), "measurements": len(elapsed)}
        print(f"{category} {method}: image AUROC {metrics[method]['image_auroc']:.5f}, "
              f"pixel AP {metrics[method]['pixel_ap']:.5f}", flush=True)

    sample = min(name for name, label in zip(ids["test"], labels, strict=True) if label)
    result = {
        "statistics": parameters, "metrics": metrics, "by_defect": groups, "timings": timings,
        "bootstraps": {method: paired_auc_interval(labels, scores, test_scores["latent"])
                       for method, scores in test_scores.items() if method != "latent"},
        "validation_border_ratio": {method: float(np.median(values)) for method, values in diagnostics.items()},
        "synthetic": probes, "example": sample,
    }
    return result, predictions


def run(root, output, device, saved_rgb):
    if output.exists():
        raise FileExistsError(output)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"device": str(device), "torch": str(torch.__version__),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "categories": {}}
    with TemporaryDirectory(dir=output.parent) as staged:
        bundle = Path(staged) / "bundle"
        figure, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
        for category, row in zip(CATEGORIES, axes, strict=True):
            measured, maps = run_category(root, bundle, category, device, saved_rgb)
            result["categories"][category] = measured
            sample = measured["example"]
            mask = model_grid_mask(root, sample)
            row[0].imshow(prepare_image(root / sample).transpose(1, 2, 0))
            row[0].set_ylabel(f"{category}\n{Path(sample).parent.name}/{Path(sample).stem}")
            for axis, method in zip(row[1:], METHODS, strict=True):
                heat = load_map(maps[method][sample][2])
                axis.imshow(heat, cmap="magma", vmin=0, vmax=np.quantile(heat, 0.995))
                axis.contour(mask, [0.5], colors="white", linewidths=0.7)
            for axis in row:
                axis.set_xticks([])
                axis.set_yticks([])
        for axis, title in zip(axes[0], ("Input", "RGB residual", "Coarse RGB residual", "Latent distance"), strict=True):
            axis.set_title(title)
        figure.savefig(bundle / "examples.png", dpi=140)
        plt.close(figure)
        (bundle / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saved-rgb", type=Path, help="Optional original texture-denoising export directory.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    run(args.root, args.output, torch.device(args.device), args.saved_rgb)
