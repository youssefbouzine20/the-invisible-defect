"""Matched MVTec AD evaluation. Run from the repository root with python -m data_tools.compare."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .audit import REFERENCE_PATH
from .evaluate import alert_metrics, load_map, load_predictions, native_pixels, pooled_pixel_metrics
from .preparation import category_image_ids


# Two VAE rankings use the same exported localization map.
RUNS = {
    "CAE Reference": ("cae/reference-cae16", {"CAE Reference": "anomaly_score"}),
    "CAE Adjusted": ("cae/adjusted-cae16", {"CAE Adjusted": "anomaly_score"}),
    "VAE": ("vae/run-all15", {"VAE Raw": "anomaly_score", "VAE Adjusted": "adjusted_score"}),
    "PatchCore": ("patchcore/all-001", {"PatchCore": "anomaly_score"}),
}
ROOT = Path("data/raw/mvtec-ad")
CATEGORIES = sorted(json.loads(REFERENCE_PATH.read_bytes())["categories"])
BANDS = ("<0.1%", "0.1%-<1%", ">=1%")


def cutoff(scores):
    """One-based min(n, ceil(.95 * (n+1))). Only normal validation scores enter."""
    n = len(scores)
    if not n or not np.isfinite(scores).all():
        raise ValueError("Expected finite validation scores")
    rank = min(n, (95 * (n + 1) + 99) // 100)
    return rank, float(sorted(scores)[rank - 1])


def read_run(folder, columns, expected):
    predictions = load_predictions(folder)
    if {k: v[0] for k, v in predictions.items()} != expected:
        raise ValueError(f"{folder}: prediction IDs or splits differ from the shared manifests")
    scores = {name: {} for name in columns}
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample_id"]
            cat, partition, group, filename = key.split("/")
            map_name = Path(filename).with_suffix(".npy").name
            valid_paths = {
                Path("maps", cat, partition, group, map_name),
                Path(cat, row["split"], group, map_name),
            }
            if (row.get("category", cat) != cat or row.get("defect_type", group) != group
                    or row.get("label", str(int(group != "good"))) != str(int(group != "good"))
                    or Path(row["map_path"]) not in valid_paths):
                raise ValueError(f"{folder}: inconsistent metadata for {key}")
            for name, column in columns.items():
                value = float(row[column])
                if not math.isfinite(value):
                    raise ValueError(f"{folder}: invalid {column} for {key}")
                scores[name][key] = value
    return predictions, scores


def pixel_ranks(positive, background, block=24_000_000):
    """Exact pooled AUROC and AP with bounded negative-score memory and full ties."""
    levels, counts = np.unique(positive, return_counts=True)
    if not len(levels) or not background.tell():
        raise ValueError("Both pixel classes are required")
    below = np.zeros(len(levels), dtype=np.int64)
    equal = np.zeros_like(below)
    background.seek(0)
    total = 0
    while True:
        chunk = np.fromfile(background, dtype=np.float32, count=block)
        if not len(chunk):
            break
        chunk.sort()
        total += len(chunk)
        for start in range(0, len(levels), 250_000):
            part = slice(start, start + 250_000)
            left = chunk.searchsorted(levels[part], side="left")
            below[part] += left
            equal[part] += chunk.searchsorted(levels[part], side="right") - left
        del chunk

    auc = np.dot(counts, below + 0.5 * equal) / (len(positive) * total)
    tp = counts[::-1].cumsum()[::-1]
    ap = np.dot(counts, tp / (tp + total - below)) / len(positive)
    return float(auc), float(ap)


def localize(cat, test, predictions):
    """Pool all test pixels including normals. Keep individual defect AP separately."""
    details, positives = {}, []
    with tempfile.TemporaryFile() as background:
        for key in test:
            truth, values = native_pixels(ROOT, key, load_map(predictions[key][2]))
            values[~truth].tofile(background)
            if not truth.any():
                continue
            fg = values[truth]
            positives.append(fg)
            area = float(truth.mean())
            details[key] = {
                "mask_fraction": area,
                "size_band": BANDS[0 if area < .001 else 1 if area < .01 else 2],
                "peak_hit": bool(fg.max() == values.max()),
                "pixel_ap": pooled_pixel_metrics(truth, values)[1],
            }
        if len(details) != sum(key.split("/")[2] != "good" for key in test):
            raise ValueError(f"Missing mask for {cat}")
        scores = np.concatenate(positives)
        positives.clear()
        auroc, ap = pixel_ranks(scores, background)
    return {"pixel_auroc": auroc, "pixel_ap": ap}, details


def detect(cat, model, family, val, test, scores, details):
    rank, threshold = cutoff([scores[k] for k in val])
    labels = np.array([k.split("/")[2] != "good" for k in test])
    values = np.array([scores[k] for k in test])
    stats = alert_metrics(labels, values, threshold)
    summary = {
        "category": cat, "model": model, "map_family": family,
        "n_validation": len(val), "rank": rank, "n_test": len(test),
        "image_auroc": roc_auc_score(labels, values),
        "image_ap": average_precision_score(labels, values),
        **stats, "fpr": stats["false_positives"] / int((~labels).sum()),
    }
    rows = []
    for key in test:
        defect = key.split("/")[2]
        rows.append({
            "category": cat, "model": model, "sample_id": key, "defect": defect,
            "score": scores[key], "threshold": threshold, "alert": scores[key] > threshold,
            **details.get(key, {}),
        })
    return summary, rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare():
    splits, expected, sources = {}, {}, {}
    for cat in CATEGORIES:
        manifest = Path("splits") / f"{cat}.json"
        val, test = [category_image_ids(ROOT, manifest, cat, split)
                     for split in ("validation", "test")]
        splits[cat] = val, test
        expected.update(dict.fromkeys(val, "validation"))
        expected.update(dict.fromkeys(test, "test"))
        sources[manifest.as_posix()] = digest(manifest)
    if len(expected) != 2451 or list(expected.values()).count("test") != 1725:
        raise ValueError("Unexpected shared evaluation coverage")

    inputs = {}
    for family, (run, columns) in RUNS.items():
        folder = Path("outputs") / run
        for name in ("predictions.csv", "run.json"):
            file = folder / name
            sources[file.as_posix()] = digest(file)
        inputs[family] = read_run(folder, columns, expected)

    detection, localization, samples = [], [], []
    for i, (cat, (val, test)) in enumerate(splits.items(), 1):
        print(f"[{i:02d}/{len(splits)}] {cat}", end="", flush=True)
        for family, (predictions, rankings) in inputs.items():
            for key in val:
                load_map(predictions[key][2])
            pixels, details = localize(cat, test, predictions)
            localization.append({"category": cat, "map_family": family, **pixels})
            for model, scores in rankings.items():
                row, cases = detect(cat, model, family, val, test, scores, details)
                detection.append(row)
                samples.extend(cases)
            print(f" | {family}", end="", flush=True)
        print(flush=True)

    images = pd.DataFrame(detection)
    pixels = pd.DataFrame(localization)
    cases = pd.DataFrame(samples)
    if (len(images) != 75 or len(pixels) != 60 or len(cases) != 8625
            or cases.duplicated(["model", "sample_id"]).any()):
        raise ValueError("Incomplete evaluation")
    positives = cases.loc[cases.defect != "good"]
    def breakdown(column):
        return positives.groupby(["category", "model", column], as_index=False).agg(
            images=("sample_id", "size"), detected=("alert", "sum"), recall=("alert", "mean"),
            median_image_pixel_ap=("pixel_ap", "median"), peak_rate=("peak_hit", "mean")
        )
    image_metrics = ["image_auroc", "image_ap", "f1", "recall", "fpr"]
    image_macro = images.groupby(["model", "map_family"], sort=False)[image_metrics].mean()
    pixel_macro = pixels.groupby("map_family")[["pixel_auroc", "pixel_ap"]].mean()
    macro = image_macro.reset_index().join(pixel_macro, on="map_family", validate="many_to_one")
    return {
        "image_metrics": images, "pixel_metrics": pixels, "macro": macro,
        "per_image": cases, "by_defect": breakdown("defect"), "by_size": breakdown("size_band")
    }, sources


def publish(directory, tables, sources):
    directory.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        with (directory / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            table.to_csv(f, index=False, lineterminator="\n")
    manifest = {
        "runs": RUNS, "categories": CATEGORIES, "sha256": sources,
        "threshold": "min(n, ceil(0.95*(n+1))), one-based normal validation rank, score > threshold",
        "pixels": "bilinear to native mask, all test pixels pooled within category",
        "macro": "arithmetic mean across categories. Both VAE scores use one map family.",
    }
    with (directory / "protocol.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison/all15"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new --output directory.")
    tables, sources = compare()
    publish(args.output, tables, sources)
    print(tables["macro"].round(5).to_string(index=False))
    print(f"Saved {args.output}")
