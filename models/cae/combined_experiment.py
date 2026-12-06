"""Evaluate dual scoring and fixed fine–coarse fusion on the frozen CAEs."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import category_image_ids, prepare_image

from . import combined_scoring
from .coarse_scoring import coarse_rgb_kernel
from .coarse_transfer import ADJUSTED, RAW, ROOT, digest, read_json
from .coarse_transfer import OUTPUT as COARSE
from .export import load_checkpoint
from .model import reconstruction_error

OUTPUT = Path("outputs/cae/combined-cae16")
VARIANTS = ("dual", "fine-coarse")
CUDA = torch.device("cuda")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def export_category(root, category, rows, runs, adjusted_entry, bundles, writers, kernel):
    raw, adjusted, coarse = rows
    adjusted_dir = runs[1]
    checkpoint = adjusted_dir / adjusted_entry["checkpoint"]
    reference_path = adjusted_dir / adjusted_entry["reference"]["path"]
    with np.load(reference_path, allow_pickle=False) as archive:
        median, scale = (torch.from_numpy(archive[name]).to(CUDA) for name in ("median", "scale"))
    model, _ = load_checkpoint(checkpoint, CUDA)
    split_path = Path("splits") / f"{category}.json"
    ids = {split: category_image_ids(root, split_path, category, split) for split in ("validation", "test")}
    expected = {name: split for split, names in ids.items() for name in names}
    if expected != {name: row[0] for name, row in raw.items()}:
        raise ValueError(f"Unexpected evaluation IDs for {category}.")
    live_checks = {names[0] for names in ids.values()}
    max_score_diff = max_pixel_diff = max_live_diff = 0.0
    for name, (split, _, raw_path) in raw.items():
        _, archived_score, _ = adjusted[name]
        residual = torch.from_numpy(load_map(raw_path))[None].to(CUDA)
        dual_score, dual_map = combined_scoring.dual_prediction(residual, kernel, median, scale)
        archived_map = load_map(coarse[name][2])
        np.testing.assert_allclose(dual_map[0].cpu().numpy(), archived_map, atol=1e-6, rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(dual_score.item(), archived_score, atol=1e-6, rtol=1e-6, err_msg=name)
        max_score_diff = max(max_score_diff, abs(dual_score.item() - archived_score))
        max_pixel_diff = max(max_pixel_diff, float(np.abs(dual_map[0].cpu().numpy() - archived_map).max()))

        coarse_tensor = torch.from_numpy(archived_map)[None].to(CUDA)
        fusion_score, fusion_map = combined_scoring.fine_coarse_prediction(residual, coarse_tensor)
        if name in live_checks:
            image = torch.from_numpy(prepare_image(root / name))[None].to(CUDA)
            live = reconstruction_error(image, model(image))
            torch.testing.assert_close(live, residual, atol=1e-6, rtol=1e-6, msg=name)
            live_score, live_map = combined_scoring.dual_prediction(live, kernel, median, scale)
            torch.testing.assert_close(live_score, dual_score)
            torch.testing.assert_close(live_map, dual_map)
            live_fusion, live_fusion_map = combined_scoring.fine_coarse_prediction(live, live_map)
            torch.testing.assert_close(live_fusion, fusion_score)
            torch.testing.assert_close(live_fusion_map, fusion_map)
            max_live_diff = max(max_live_diff, (live - residual).abs().max().item())

        relative = Path("maps") / Path(name).with_suffix(".npy")
        for bundle in bundles.values():
            (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(coarse[name][2], bundles["dual"] / relative)
        np.save(bundles["fine-coarse"] / relative, fusion_map[0].cpu().numpy())
        writers["dual"].writerow([name, split, archived_score, relative.as_posix()])
        writers["fine-coarse"].writerow([name, split, fusion_score.item(), relative.as_posix()])
    return {"verified_images": len(raw), "live_checks": len(live_checks), "max_score_diff": max_score_diff,
            "max_map_diff": max_pixel_diff, "max_live_residual_diff": max_live_diff}


def run(root, coarse_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    runs = RAW, ADJUSTED, coarse_dir
    predictions = [load_predictions(path) for path in runs]
    manifests = [read_json(path / "run.json") for path in runs]
    prior = read_json(coarse_dir / "comparison.json")
    categories = sorted(manifests[0]["categories"])
    expected_ids = {name: row[0] for name, row in predictions[0].items()}
    if any({name: row[0] for name, row in rows.items()} != expected_ids for rows in predictions[1:]):
        raise ValueError("Frozen exports must have matching IDs and splits.")
    if len(categories) != 15 or any(set(m["categories"]) != set(categories) for m in manifests):
        raise ValueError("Expected all 15 categories in each source export.")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True
    kernel = coarse_rgb_kernel(CUDA)
    with TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / "run"
        bundles = {variant: work / variant for variant in VARIANTS}
        entries = {variant: {} for variant in VARIANTS}
        parity = {}
        with ExitStack() as stack:
            writers = {}
            for variant, bundle in bundles.items():
                bundle.mkdir(parents=True)
                stream = stack.enter_context((bundle / "predictions.csv").open("w", newline="", encoding="utf-8"))
                writers[variant] = csv.writer(stream)
                writers[variant].writerow(["sample_id", "split", "anomaly_score", "map_path"])
            for category in categories:
                raw_entry, adjusted, coarse = (manifest["categories"][category] for manifest in manifests)
                hashes = {digest(folder / entry["checkpoint"])
                          for folder, entry in zip(runs, (raw_entry, adjusted, coarse))}
                if hashes != {adjusted["checkpoint_sha256"]} or coarse["checkpoint_sha256"] not in hashes:
                    raise ValueError(f"Frozen checkpoints differ for {category}.")
                for variant, bundle in bundles.items():
                    source = adjusted if variant == "dual" else coarse
                    paths = [source["checkpoint"]]
                    if variant == "dual":
                        paths.append(source["reference"]["path"])
                    for path in paths:
                        (bundle / path).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile((ADJUSTED if variant == "dual" else coarse_dir) / path, bundle / path)
                    entries[variant][category] = {**source, "score_rule": (
                        "adjusted image score; ungated coarse RGB map" if variant == "dual"
                        else "top 502 of equal-weight raw and coarse RGB map")}
                rows = [{name: row for name, row in run_rows.items() if name.split("/", 1)[0] == category}
                        for run_rows in predictions]
                parity[category] = export_category(root, category, rows, runs, adjusted, bundles, writers, kernel)
                print(f"Exported and verified both scorers for {category}.", flush=True)

        produced = {variant: load_predictions(bundle) for variant, bundle in bundles.items()}
        comparison = {}
        for category in categories:
            metrics = {variant: evaluate_category(root, category, {
                name: row for name, row in rows.items() if name.split("/", 1)[0] == category})
                for variant, rows in produced.items()}
            dual = metrics["dual"]
            for source, keys in (("adjusted", ("image_auroc", "image_ap", "alerts", "failure_examples", "by_defect")),
                                 ("coarse", ("pixel_auroc", "pixel_ap"))):
                if any(dual[key] != prior[category][source][key] for key in keys):
                    raise ValueError(f"Dual metrics differ from the frozen {source} reference for {category}.")
            comparison[category] = {**prior[category], **metrics}
            print(f"Evaluated both variants on native-resolution {category} masks.", flush=True)

        base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        sources = {path.name: {name: digest(path / name) for name in ("run.json", "predictions.csv")} for path in runs}
        for variant, bundle in bundles.items():
            save_json(bundle / "run.json", {
                "model": f"CAE with {variant} scoring", "exploratory": True, "git_commit": base_commit,
                "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
                "device": "cuda", "gpu": torch.cuda.get_device_name(CUDA), "sources": sources,
                "scoring_sha256": {path.name: digest(path) for path in (Path(__file__), Path(combined_scoring.__file__))},
                "categories": entries[variant], "prediction_count": len(produced[variant]),
                "reconstruction_cudnn_tf32": True, "coarse_cudnn_tf32": False,
            })
        save_json(work / "comparison.json", comparison)
        save_json(work / "parity.json", parity)
        work.rename(output)


def benchmark(root, output):
    entries = read_json(ADJUSTED / "run.json")["categories"]
    target = output / "benchmarks"
    target.mkdir(parents=True, exist_ok=False)
    for index, (category, entry) in enumerate(sorted(entries.items())):
        reference = str(ADJUSTED / entry["reference"]["path"])
        modes = [("adjusted", ["--reference", reference, "--backend", "torch"]),
                 ("coarse", ["--coarse-rgb"]), ("dual", ["--dual-reference", reference]),
                 ("fine-coarse", ["--fine-coarse"])]
        first = index % len(modes)
        for variant, flags in modes[first:] + modes[:first]:
            folder = target / variant
            folder.mkdir(exist_ok=True)
            subprocess.run([
                sys.executable, "-m", "models.cae.benchmark", "--device", "cuda", "--reconstruction-tf32",
                "--root", str(root), "--checkpoint", str(ADJUSTED / entry["checkpoint"]),
                "--output", str(folder / f"{category}.json"), *flags,
            ], check=True)
        print(f"Benchmarked all four modes for {category}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--coarse-dir", type=Path, default=COARSE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    if args.benchmark:
        benchmark(args.root, args.output)
    else:
        run(args.root, args.coarse_dir, args.output)
