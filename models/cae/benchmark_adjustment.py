"""Verify CUDA scoring on frozen residuals, then time each scoring pipeline."""

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data_tools.evaluate import load_map, load_predictions

from .clipping_ablation import read_json
from .normal_error import adjusted_prediction_torch


def verify(raw_dir, clipped_dir, signed_dir):
    raw = load_predictions(raw_dir)
    variants = {True: load_predictions(clipped_dir), False: load_predictions(signed_dir)}
    if any(rows.keys() != raw.keys() for rows in variants.values()):
        raise ValueError("Numerical verification requires matching exports.")
    categories = read_json(clipped_dir / "run.json")["categories"]
    parity = []
    for category, entry in categories.items():
        with np.load(clipped_dir / entry["reference"]["path"], allow_pickle=False) as ref:
            median, scale = (torch.from_numpy(ref[key]).cuda() for key in ("median", "scale"))
        for clip, rows in variants.items():
            max_score_difference = max_pixel_difference = 0.0
            count = 0
            for name, (split, _, path) in raw.items():
                if name.split("/", 1)[0] != category:
                    continue
                expected_split, expected_score, expected_path = rows[name]
                if split != expected_split:
                    raise ValueError(f"Split mismatch for {name}.")
                residual = torch.from_numpy(load_map(path)).cuda()
                score, heatmap = adjusted_prediction_torch(residual, median, scale, clip=clip)
                array = heatmap.cpu().numpy()
                expected = load_map(expected_path)
                value = score.item()
                np.testing.assert_allclose(array, expected, rtol=1e-6, atol=1e-6, err_msg=name)
                np.testing.assert_allclose(value, expected_score, rtol=1e-6, atol=1e-6, err_msg=name)
                max_score_difference = max(max_score_difference, abs(expected_score - value))
                max_pixel_difference = max(max_pixel_difference, float(np.abs(array - expected).max()))
                count += 1
            parity.append({"category": category, "clipped": clip, "images": count,
                           "max_abs_score_difference": max_score_difference,
                           "max_abs_pixel_difference": max_pixel_difference})
    return parity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/cae/reference-cae16"))
    parser.add_argument("--clipped-dir", type=Path, default=Path("outputs/cae/adjusted-cae16"))
    parser.add_argument("--signed-dir", type=Path, default=Path("outputs/cae/signed-cae16"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    args.output.mkdir(parents=True, exist_ok=False)
    parity = verify(args.raw_dir, args.clipped_dir, args.signed_dir)
    (args.output / "parity.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    print("CUDA parity verified. Starting fresh-process timings.", flush=True)
    entries = read_json(args.clipped_dir / "run.json")["categories"]
    modes = list(itertools.product(("clipped", "signed"), ("numpy", "torch")))
    for index, (category, entry) in enumerate(sorted(entries.items())):
        for variant, backend in (reversed(modes) if index % 2 else modes):
            target = args.output / variant / backend / f"{category}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-m", "models.cae.benchmark", "--device", "cuda", "--root", str(args.root),
                "--checkpoint", str(args.clipped_dir / entry["checkpoint"]),
                "--reference", str(args.clipped_dir / entry["reference"]["path"]),
                "--backend", backend, "--output", str(target),
            ]
            if variant == "signed":
                command.append("--signed")
            subprocess.run(command, check=True)
        print(f"Completed four timings for {category}.", flush=True)
