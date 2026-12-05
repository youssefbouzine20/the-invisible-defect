"""Compare raw and location-adjusted errors on frozen bottle predictions."""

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

BOTTLE_MANIFEST = Path("splits/bottle.json")
SCALE_FLOOR = 0.01
MAD_SCALE = 1.4826


def fit_reference(errors):
    median = np.median(errors, axis=0)
    mad = np.median(np.abs(errors - median), axis=0)
    scale = np.maximum(MAD_SCALE * mad, SCALE_FLOOR)
    return median, scale


def adjust_error(error, median, scale):
    return np.maximum(error - median, 0) / scale


def top_pixels(error):
    pixels = error.ravel()
    count = (pixels.size + 99) // 100
    return np.argpartition(pixels, -count)[-count:]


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


def compare(root, baseline_dir, run_dir, device):
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory: {run_dir}")
    raw = {sample_id: row for sample_id, row in load_predictions(baseline_dir).items()
           if sample_id.startswith("bottle/")}
    ids = {split: category_image_ids(root, BOTTLE_MANIFEST, "bottle", split)
           for split in ("train", "validation", "test")}
    expected = {sample_id: split for split in ("validation", "test") for sample_id in ids[split]}
    if {name: row[0] for name, row in raw.items()} != expected:
        raise ValueError("The baseline must contain the exact bottle validation and test splits.")

    metadata = json.loads((baseline_dir / "run.json").read_text(encoding="utf-8"))
    checkpoint = (baseline_dir / metadata["categories"]["bottle"]["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(baseline_dir.resolve()):
        raise ValueError("The checkpoint must be inside the baseline run folder.")
    model, saved = load_checkpoint(checkpoint, device)
    if saved["metadata"]["category"] != "bottle" or saved["metadata"]["split_sha256"] != hashlib.sha256(
        BOTTLE_MANIFEST.read_bytes()
    ).hexdigest():
        raise ValueError("The frozen checkpoint must match the bottle split manifest.")

    def predict_error(sample_id):
        image = torch.from_numpy(prepare_image(root / sample_id)).unsqueeze(0).to(device)
        return predict(model, image)[1][0].cpu().numpy()

    validation_example = ids["validation"][0]
    if not np.allclose(predict_error(validation_example), load_map(raw[validation_example][2]), atol=1e-5, rtol=3e-4):
        raise ValueError("The frozen checkpoint did not reproduce the baseline validation heatmap.")
    median, scale = fit_reference(np.stack([predict_error(sample_id) for sample_id in ids["train"]]))
    print(f"Fitted the normal-error reference from {len(ids['train'])} training bottles.", flush=True)

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as staging:
        bundle = Path(staging) / "run"
        bundle.mkdir()
        shutil.copyfile(checkpoint, bundle / "checkpoint.pt")
        np.savez(bundle / "normal_reference.npz", median=median, scale=scale)
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            for sample_id, (split, _, raw_path) in raw.items():
                heatmap = adjust_error(load_map(raw_path), median, scale)
                score = float(heatmap.ravel()[top_pixels(heatmap)].mean())
                path = Path("maps") / Path(sample_id).with_suffix(".npy")
                (bundle / path).parent.mkdir(parents=True, exist_ok=True)
                np.save(bundle / path, heatmap)
                writer.writerow([sample_id, split, score, path.as_posix()])

        adjusted = load_predictions(bundle)
        results = {
            "raw": evaluate_category(root, "bottle", raw),
            "adjusted": evaluate_category(root, "bottle", adjusted),
        }
        thresholds = {name: report["alerts"]["threshold"] for name, report in results.items()}
        diagnostics = bottle_diagnostics(root, ids["test"], raw, adjusted, median, thresholds)
        with (bundle / "diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
        manifest = {
            "model": "CAE with location-adjusted residual scoring",
            "baseline_run": baseline_dir.name,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "reference_device": str(device),
            "reference": {
                "path": "normal_reference.npz", "split": "train", "count": len(ids["train"]),
                "mad_scale": MAD_SCALE, "scale_floor": SCALE_FLOOR,
            },
            "categories": {"bottle": {
                **saved["metadata"], "checkpoint": "checkpoint.pt",
                "score_rule": "mean of largest 1% of positive deviations from local median divided by local scale",
            }},
            "prediction_count": len(adjusted),
        }
        for filename, document in (("run.json", manifest), ("comparison.json", results)):
            (bundle / filename).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(run_dir)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = compare(args.root, args.baseline_dir, args.run_dir, device)
    for name, result in results.items():
        alerts = result["alerts"]
        print(f"{name}: AUROC {result['image_auroc']:.3f}, pixel AP {result['pixel_ap']:.3f}, "
              f"missed {alerts['false_negatives']}/63, false alarms {alerts['false_positives']}/20")
