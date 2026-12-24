"""Export and evaluate the fixed coarse RGB scorer on the original CAEs."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data_tools.audit import REFERENCE_PATH
from data_tools.evaluate import evaluate_category, load_map, load_predictions

from . import coarse_scoring
from .benchmark_ssim import run as benchmark_variants
from .clipping_ablation import read_json
from .latent_scoring import paired_auc_interval
from .split_manifest import require_split

ROOT = Path("data/raw/mvtec-ad")
RAW = Path("outputs/cae/reference-cae16")
ADJUSTED = Path("outputs/cae/adjusted-cae16")
OUTPUT = Path("outputs/cae/coarse-rgb-cae16")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, raw_dir, adjusted_dir, output, device):
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    raw = load_predictions(raw_dir)
    adjusted = load_predictions(adjusted_dir)
    if {name: row[0] for name, row in raw.items()} != {name: row[0] for name, row in adjusted.items()}:
        raise ValueError("Frozen prediction IDs or splits differ.")
    raw_manifest = read_json(raw_dir / "run.json")
    adjusted_entries = read_json(adjusted_dir / "run.json")["categories"]
    archived = read_json(adjusted_dir / "comparison.json")
    raw_metrics = read_json(raw_dir / "evaluation.json")
    entries = raw_manifest["categories"]
    categories = sorted(read_json(REFERENCE_PATH)["categories"])
    for source in (entries, adjusted_entries, archived, raw_metrics, {name.split('/')[0] for name in raw}):
        if set(source) != set(categories):
            raise ValueError("Expected the same 15 MVTec AD categories in each source export.")
    for category in categories:
        entry = entries[category]
        reference = adjusted_entries[category]
        checkpoint_hash = digest(raw_dir / entry["checkpoint"])
        if (checkpoint_hash != reference["checkpoint_sha256"]
                or checkpoint_hash != digest(adjusted_dir / reference["checkpoint"])):
            raise ValueError(f"Frozen checkpoints disagree for {category}.")
        manifest = Path("splits") / f"{category}.json"
        require_split(manifest, entry["split_sha256"])
        require_split(manifest, reference["split_sha256"])
        if raw_metrics[category] != archived[category]["raw"]:
            raise ValueError(f"Archived raw metrics disagree for {category}.")
        entry.update(checkpoint_sha256=checkpoint_hash, score_rule="eight-pixel RGB averaging, mean of top 502")

    kernel = coarse_scoring.coarse_rgb_kernel(device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "run"
        (bundle / "checkpoints").mkdir(parents=True)
        for entry in entries.values():
            shutil.copyfile(raw_dir / entry["checkpoint"], bundle / entry["checkpoint"])
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            with torch.inference_mode():
                for name, (split, _, path) in raw.items():
                    residual = torch.from_numpy(load_map(path))[None].to(device)
                    heat = coarse_scoring.coarse_rgb_map(residual, kernel)
                    score = coarse_scoring.pooling(heat).item()
                    relative = Path("maps") / Path(name).with_suffix(".npy")
                    (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
                    np.save(bundle / relative, heat[0].cpu().numpy())
                    writer.writerow([name, split, score, relative.as_posix()])
        print(f"Exported {len(raw)} fixed coarse maps. Evaluating native-resolution masks.", flush=True)

        predictions = load_predictions(bundle)
        comparison = {}
        for category in categories:
            subset = {name: row for name, row in predictions.items() if name.split("/", 1)[0] == category}
            metrics = evaluate_category(root, category, subset)
            test = [name for name in subset if subset[name][0] == "test"]
            labels = np.array([Path(name).parent.name != "good" for name in test])
            scores = np.array([subset[name][1] for name in test])
            intervals = {method: paired_auc_interval(labels, np.array([rows[name][1] for name in test]), scores)
                         for method, rows in (("raw", raw), ("adjusted", adjusted))}
            comparison[category] = {**archived[category], "coarse": metrics, "image_auroc_paired": intervals}
            print(f"Evaluated {category}.", flush=True)

        manifest = {
            "model": "CAE with coarse RGB residual scoring", "exploratory": True,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "scoring_sha256": {path.name: digest(path) for path in (Path(__file__), Path(coarse_scoring.__file__))},
            "sources": {path.name: {name: digest(path / name) for name in ("run.json", "predictions.csv")}
                        for path in (raw_dir, adjusted_dir)},
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "scoring_tf32": False, "categories": entries, "prediction_count": len(predictions),
        }
        for name, document in (("run.json", manifest), ("comparison.json", comparison)):
            (bundle / name).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--adjusted-dir", type=Path, default=ADJUSTED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark the three scorers in fresh CUDA processes.")
    args = parser.parse_args()
    if (args.benchmark or args.device == "cuda") and not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    if args.benchmark:
        benchmark_variants(args.root, args.adjusted_dir, args.output / "benchmarks",
                           candidate="coarse-rgb", reconstruction_tf32=False)
    else:
        run(args.root, args.raw_dir, args.adjusted_dir, args.output, torch.device(args.device))
