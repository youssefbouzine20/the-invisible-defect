"""Isolate residual clipping using the two frozen score exports."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_tools.evaluate import evaluate_category, load_map, load_predictions

from .normal_error import adjusted_prediction, top_pixels

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(root, raw_dir, clipped_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    raw = load_predictions(raw_dir)
    clipped = load_predictions(clipped_dir)
    if raw.keys() != clipped.keys():
        raise ValueError("Raw and clipped export IDs differ.")
    manifest = read_json(clipped_dir / "run.json")
    baseline = read_json(raw_dir / "run.json")
    archived = read_json(clipped_dir / "comparison.json")
    categories = manifest["categories"]
    expected = {name.split("/", 1)[0] for name in raw}
    if any(set(entries) != expected for entries in (categories, archived, baseline["categories"])):
        raise ValueError("Frozen export categories differ.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        bundle = Path(scratch) / "run"
        bundle.mkdir()
        samples = []
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            for category, entry in categories.items():
                checkpoint = clipped_dir / entry["checkpoint"]
                raw_checkpoint = raw_dir / baseline["categories"][category]["checkpoint"]
                if (hashlib.sha256(checkpoint.read_bytes()).hexdigest() != entry["checkpoint_sha256"]
                        or raw_checkpoint.read_bytes() != checkpoint.read_bytes()):
                    raise ValueError(f"Frozen checkpoints disagree for {category}.")
                for path in (entry["checkpoint"], entry["reference"]["path"]):
                    target = bundle / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(clipped_dir / path, target)
                with np.load(bundle / entry["reference"]["path"], allow_pickle=False) as ref:
                    median, scale = ref["median"], ref["scale"]
                for name, (split, _, path) in raw.items():
                    if name.split("/", 1)[0] != category:
                        continue
                    frozen_split, frozen_score, frozen_path = clipped[name]
                    signed_score, signed = adjusted_prediction(load_map(path), median, scale, clip=False)
                    positive = np.maximum(signed, 0)
                    positive_score = float(positive.ravel()[top_pixels(positive)].mean())
                    if (split != frozen_split or frozen_score != positive_score
                            or not np.array_equal(positive, load_map(frozen_path))):
                        raise ValueError(f"Could not reproduce the frozen clipped output for {name}.")
                    negative = int(np.count_nonzero(signed < 0))
                    selected_negative = negative > signed.size - (signed.size + 99) // 100
                    samples.append({
                        "sample_id": name, "split": split, "pixels": signed.size,
                        "clipped_pixels": negative, "already_zero_pixels": int(np.count_nonzero(signed == 0)),
                        "negative_in_top_one_percent": selected_negative,
                        "clipped_score": frozen_score, "signed_score": signed_score,
                    })
                    relative = Path("maps") / Path(name).with_suffix(".npy")
                    (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
                    np.save(bundle / relative, signed)
                    writer.writerow([name, split, signed_score, relative.as_posix()])
                entry["score_rule"] = "mean of largest 1% of signed local median/MAD deviations"
        with (bundle / "clipping.csv").open("w", newline="", encoding="utf-8") as stream:
            diagnostics = csv.DictWriter(stream, fieldnames=list(samples[0]))
            diagnostics.writeheader()
            diagnostics.writerows(samples)

        predictions = load_predictions(bundle)
        comparison = {}
        for category in categories:
            subset = {name: row for name, row in predictions.items() if name.split("/", 1)[0] == category}
            metrics = evaluate_category(root, category, subset)
            comparison[category] = {
                "clipped": {m: archived[category]["adjusted"][m] for m in METRICS},
                "signed": {m: metrics[m] for m in METRICS},
            }
            print(f"Evaluated signed native-resolution maps for {category}.", flush=True)
        manifest.update(model="CAE with signed location-adjusted residuals", exploratory=True,
                        clipped_run=clipped_dir.name, scoring_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for filename, value in (("comparison.json", comparison), ("run.json", manifest)):
            (bundle / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/cae/reference-cae16"))
    parser.add_argument("--clipped-dir", type=Path, default=Path("outputs/cae/adjusted-cae16"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cae/signed-cae16"))
    args = parser.parse_args()
    run(args.root, args.raw_dir, args.clipped_dir, args.output)
