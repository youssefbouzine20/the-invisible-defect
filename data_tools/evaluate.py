"""Evaluate frozen anomaly scores and maps under the shared MVTec AD protocol."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from .preparation import category_image_ids


def bottle_threshold(validation_scores):
    if len(validation_scores) != 42:
        raise ValueError("Bottle calibration requires exactly 42 normal validation scores.")
    return float(sorted(validation_scores)[40])


def alert_metrics(labels, scores, threshold):
    alerts = scores > threshold
    tp = int(np.count_nonzero(labels & alerts))
    fp = int(np.count_nonzero(~labels & alerts))
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    return {
        "threshold": threshold, "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
    }


def load_predictions(run_dir):
    predictions = {}
    used_maps = set()
    with (run_dir / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "split", "anomaly_score", "map_path"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing prediction columns in {run_dir}")
        for row in reader:
            sample_id = row["sample_id"]
            score = float(row["anomaly_score"])
            path = (run_dir / row["map_path"]).resolve()
            if sample_id in predictions or path in used_maps:
                raise ValueError(f"Duplicate prediction or map for {sample_id}")
            if not path.is_relative_to(run_dir.resolve()) or not math.isfinite(score):
                raise ValueError(f"Invalid map path or score for {sample_id}")
            predictions[sample_id] = row["split"], score, path
            used_maps.add(path)
    if not predictions:
        raise ValueError(f"No predictions in {run_dir}")
    return predictions


def load_map(path):
    heatmap = np.load(path, allow_pickle=False)
    if heatmap.shape != (224, 224) or heatmap.dtype != np.float32 or not np.isfinite(heatmap).all():
        raise ValueError(f"Expected a finite 224 x 224 float32 heatmap: {path}")
    return heatmap


def native_pixels(root, sample_id, heatmap):
    category, _, group, filename = Path(sample_id).parts
    with Image.open(root / sample_id) as image:
        size = image.size
    scores = np.array(Image.fromarray(heatmap).resize(size, Image.Resampling.BILINEAR))
    if group == "good":
        return np.zeros(scores.size, dtype=bool), scores.ravel()
    mask_path = root / category / "ground_truth" / group / (Path(filename).stem + "_mask.png")
    with Image.open(mask_path) as image:
        if image.size != size:
            raise ValueError(f"Mask size differs from image: {sample_id}")
        mask = np.array(image.convert("L")) > 0
    if not mask.any():
        raise ValueError(f"Empty defect mask: {sample_id}")
    return mask.ravel(), scores.ravel()


def pooled_pixel_metrics(labels, scores):
    """Compute exact binary AUROC/AP while grouping ties at positive scores."""
    positive = scores[labels]
    negative = scores[~labels]
    negative.sort()
    levels, counts = np.unique(positive, return_counts=True)
    below = np.searchsorted(negative, levels, side="left")
    at_or_below = np.searchsorted(negative, levels, side="right")
    # Each positive-negative pair contributes one for a correct rank and half for a tie.
    auc = np.dot(counts, (below + at_or_below) * 0.5) / (len(positive) * len(negative))
    # Recall changes only at positive scores. Include every tie in the threshold precision.
    true_positives = np.cumsum(counts[::-1])[::-1]
    false_positives = len(negative) - below
    precision = true_positives / (true_positives + false_positives)
    ap = np.dot(counts, precision) / len(positive)
    return float(auc), float(ap)


def evaluate_category(root, category, predictions):
    manifest = Path("splits") / f"{category}.json"
    validation = category_image_ids(root, manifest, category, "validation")
    test = category_image_ids(root, manifest, category, "test")
    expected = {**dict.fromkeys(validation, "validation"), **dict.fromkeys(test, "test")}
    if expected != {name: row[0] for name, row in predictions.items()}:
        raise ValueError(f"Incomplete or unexpected evaluation IDs for {category}")

    validation_scores = []
    for name in validation:
        _, score, path = predictions[name]
        load_map(path)
        validation_scores.append(score)
    threshold = bottle_threshold(validation_scores) if category == "bottle" else None
    groups = [Path(name).parent.name for name in test]
    labels = np.array([group != "good" for group in groups])
    image_scores = np.array([predictions[name][1] for name in test])

    pixel_labels, pixel_scores = [], []
    size_bands = ("<0.1%", "0.1%-<1%", ">=1%")
    by_size = {band: {"pixel_ap": [], "detected": 0} for band in size_bands}
    by_group = Counter(group for group in groups if group != "good")
    detected_by_group = Counter()
    examples = {"false_alarms": [], "missed_defects": []}
    for name, group, score in zip(test, groups, image_scores):
        truth, scores = native_pixels(root, name, load_map(predictions[name][2]))
        pixel_labels.append(truth)
        pixel_scores.append(scores)
        if threshold is not None and (score > threshold) != (group != "good"):
            examples["false_alarms" if group == "good" else "missed_defects"].append(name)
        if group == "good":
            continue
        fraction = truth.mean()
        band = size_bands[0 if fraction < 0.001 else 1 if fraction < 0.01 else 2]
        by_size[band]["pixel_ap"].append(float(average_precision_score(truth, scores)))
        if threshold is not None and score > threshold:
            by_size[band]["detected"] += 1
            detected_by_group[group] += 1

    all_labels = np.concatenate(pixel_labels)
    all_scores = np.concatenate(pixel_scores)
    del pixel_labels, pixel_scores
    pixel_auc, pixel_ap = pooled_pixel_metrics(all_labels, all_scores)
    return {
        "validation_count": len(validation), "test_count": len(test),
        "image_auroc": float(roc_auc_score(labels, image_scores)),
        "image_ap": float(average_precision_score(labels, image_scores)),
        "pixel_auroc": pixel_auc,
        "pixel_ap": pixel_ap,
        "alerts": alert_metrics(labels, image_scores, threshold) if threshold is not None else None,
        "failure_examples": examples if threshold is not None else None,
        "by_defect": {group: {"total": total, "detected": detected_by_group[group] if threshold is not None else None}
                      for group, total in sorted(by_group.items())},
        "by_size": {
            band: {"total": len(values["pixel_ap"]),
                   "detected": values["detected"] if threshold is not None else None,
                   "median_pixel_ap": float(np.median(values["pixel_ap"])) if values["pixel_ap"] else None}
            for band, values in by_size.items()
        },
    }


def evaluate(root, run_dir):
    by_category = {}
    for name, row in load_predictions(run_dir).items():
        category = name.split("/", 1)[0]
        by_category.setdefault(category, {})[name] = row
    return {category: evaluate_category(root, category, predictions)
            for category, predictions in sorted(by_category.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root, args.run_dir)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Evaluated {', '.join(report)} and wrote {args.output}")
