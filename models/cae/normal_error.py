"""Compare raw and location-adjusted errors on frozen CAE predictions."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import category_image_ids, prepare_image

from .export import load_checkpoint
from .model import predict

SCALE_FLOOR = 0.01
MAD_SCALE = 1.4826


def fit_reference(errors):
    median = np.median(errors, axis=0)
    mad = np.median(np.abs(errors - median), axis=0)
    scale = np.maximum(MAD_SCALE * mad, SCALE_FLOOR)
    return median, scale


def adjust_error(error, median, scale, *, clip=True):
    excess = error - median
    if clip:
        excess = np.maximum(excess, 0)
    return excess / scale


def top_pixels(error):
    pixels = error.ravel()
    count = (pixels.size + 99) // 100
    return np.argpartition(pixels, -count)[-count:]


def adjusted_prediction(error, median, scale, *, clip=True):
    heatmap = adjust_error(error, median, scale, clip=clip)
    return float(heatmap.ravel()[top_pixels(heatmap)].mean()), heatmap


def adjusted_prediction_torch(error, median, scale, *, clip=True):
    """Normalize a single residual map and pool on its existing device."""
    excess = error - median
    if clip:
        excess = excess.clamp_min(0)
    heatmap = excess / scale
    count = (heatmap.numel() + 99) // 100
    return heatmap.flatten().topk(count).values.mean(), heatmap


def bottle_diagnostics(root, test_ids, raw, adjusted, median, thresholds):
    """Measure overlap with annotated defects and locations with high normal error."""
    common_error = median >= np.quantile(median, 0.9)
    rows = []
    for sample_id in test_ids:
        group = Path(sample_id).parent.name
        raw_map = load_map(raw[sample_id][2])
        adjusted_map = load_map(adjusted[sample_id][2])
        defect = np.zeros(raw_map.shape, dtype=bool)
        if group != "good":
            mask_path = root / "bottle" / "ground_truth" / group / f"{Path(sample_id).stem}_mask.png"
            with Image.open(mask_path) as mask:
                defect = np.asarray(mask.convert("L").resize(raw_map.shape[::-1], Image.Resampling.NEAREST)) > 0

        row = {
            "sample_id": sample_id,
            "defect_type": group,
            "defect_pixel_fraction": float(defect.mean()),
            "raw_mean_in_defect": float(raw_map[defect].mean()) if defect.any() else None,
            "raw_mean_outside_defect": float(raw_map[~defect].mean()),
        }
        for name, heatmap, score in (
            ("raw", raw_map, raw[sample_id][1]), ("adjusted", adjusted_map, adjusted[sample_id][1]),
        ):
            top = top_pixels(heatmap)
            row[f"{name}_score"] = score
            row[f"{name}_alert"] = score > thresholds[name]
            row[f"{name}_top_in_defect"] = float(defect.ravel()[top].mean())
            row[f"{name}_top_in_common_error_outside_defect"] = float((common_error & ~defect).ravel()[top].mean())
        rows.append(row)
    return rows


def export_category(root, baseline_dir, source, bundle, writer, category, raw, device, single_category):
    split_manifest = Path("splits") / f"{category}.json"
    ids = {split: category_image_ids(root, split_manifest, category, split)
           for split in ("train", "validation", "test")}
    expected = {sample_id: split for split in ("validation", "test") for sample_id in ids[split]}
    if {name: row[0] for name, row in raw.items()} != expected:
        raise ValueError(f"The baseline must contain the exact {category} validation and test splits.")

    checkpoint = (baseline_dir / source["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(baseline_dir.resolve()):
        raise ValueError("The checkpoint must be inside the baseline run folder.")
    model, saved = load_checkpoint(checkpoint, device)
    if saved["metadata"]["category"] != category or saved["metadata"]["split_sha256"] != hashlib.sha256(
        split_manifest.read_bytes()
    ).hexdigest():
        raise ValueError(f"The frozen checkpoint must match the {category} split manifest.")

    def predict_error(sample_id):
        image = torch.from_numpy(prepare_image(root / sample_id)).unsqueeze(0).to(device)
        return predict(model, image)[1][0].cpu().numpy()

    median, scale = fit_reference(np.stack([predict_error(sample_id) for sample_id in ids["train"]]))
    print(f"{category}: fitted the reference on {len(ids['train'])} healthy images.", flush=True)

    checkpoint_path = Path("checkpoint.pt") if single_category else Path("checkpoints") / f"{category}.pt"
    reference_path = Path("normal_reference.npz") if single_category else Path("references") / f"{category}.npz"
    for path in (checkpoint_path, reference_path):
        (bundle / path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, bundle / checkpoint_path)
    np.savez(bundle / reference_path, median=median, scale=scale)
    for sample_id, (split, _, raw_path) in raw.items():
        error = load_map(raw_path)
        if not np.allclose(predict_error(sample_id), error, atol=1e-5, rtol=3e-4):
            raise ValueError(f"The checkpoint did not reproduce the baseline heatmap for {sample_id}.")
        score, heatmap = adjusted_prediction(error, median, scale)
        path = Path("maps") / Path(sample_id).with_suffix(".npy")
        (bundle / path).parent.mkdir(parents=True, exist_ok=True)
        np.save(bundle / path, heatmap)
        writer.writerow([sample_id, split, score, path.as_posix()])
    return {
        **saved["metadata"],
        "checkpoint": checkpoint_path.as_posix(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "reference": {"path": reference_path.as_posix(), "split": "train", "count": len(ids["train"]),
                      "mad_scale": MAD_SCALE, "scale_floor": SCALE_FLOOR},
        "score_rule": "mean of largest 1% of positive deviations from local median divided by local scale",
    }


def compare(root, baseline_dir, run_dir, device, categories=None):
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory: {run_dir}")
    metadata = json.loads((baseline_dir / "run.json").read_text(encoding="utf-8"))
    available = metadata["categories"]
    categories = sorted(available) if categories is None else list(dict.fromkeys(categories))
    if not categories or set(categories) - available.keys():
        raise ValueError("Choose categories present in the baseline run.")
    by_category = {category: {} for category in available}
    for sample_id, row in load_predictions(baseline_dir).items():
        category = sample_id.split("/", 1)[0]
        if category not in by_category:
            raise ValueError(f"Unexpected category in baseline predictions: {sample_id}")
        by_category[category][sample_id] = row

    single_bottle = categories == ["bottle"]
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as staging:
        bundle = Path(staging) / "run"
        bundle.mkdir()
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            entries = {
                category: export_category(root, baseline_dir, available[category], bundle, writer, category,
                                          by_category[category], device, len(categories) == 1)
                for category in categories
            }

        adjusted = load_predictions(bundle)
        results = {}
        for category in categories:
            raw = by_category[category]
            adjusted_category = {sample_id: adjusted[sample_id] for sample_id in raw}
            results[category] = {
                "raw": evaluate_category(root, category, raw),
                "adjusted": evaluate_category(root, category, adjusted_category),
            }
            print(f"{category}: evaluated both scoring methods.", flush=True)
            if category == "bottle":
                test = category_image_ids(root, Path("splits/bottle.json"), category, "test")
                thresholds = {name: row["alerts"]["threshold"] for name, row in results[category].items()}
                with np.load(bundle / entries[category]["reference"]["path"], allow_pickle=False) as reference:
                    diagnostics = bottle_diagnostics(root, test, raw, adjusted_category, reference["median"], thresholds)
                with (bundle / "diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
                    diagnostics_writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
                    diagnostics_writer.writeheader()
                    diagnostics_writer.writerows(diagnostics)

        manifest = {
            "model": "CAE with location-adjusted residual scoring",
            "baseline_run": baseline_dir.name,
            "git_commit": metadata.get("git_commit"),
            "scoring_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
            "device": str(device),
            "reference_device": str(device),
            "categories": entries,
            "prediction_count": len(adjusted),
        }
        if single_bottle:
            for key in ("reference", "checkpoint_sha256"):
                manifest[key] = entries["bottle"][key]
            results = results["bottle"]
        for filename, document in (("run.json", manifest), ("comparison.json", results)):
            (bundle / filename).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(run_dir)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", help="Defaults to every category in the baseline run.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but this PyTorch environment cannot access it.")
    compare(args.root, args.baseline_dir, args.run_dir, torch.device(args.device), args.categories)
    print(f"Published paired results to {args.run_dir}")
