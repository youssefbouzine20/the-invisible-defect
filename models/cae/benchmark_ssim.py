"""Benchmark raw, clipped location-adjusted and SSIM scores under matched CUDA settings."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(root, adjusted_dir, output, *, candidate="ssim", reconstruction_tf32=True):
    entries = json.loads((adjusted_dir / "run.json").read_text(encoding="utf-8"))["categories"]
    output.mkdir(parents=True, exist_ok=False)
    precision_options = ["--reconstruction-tf32"] if reconstruction_tf32 else []
    for index, (category, entry) in enumerate(sorted(entries.items())):
        modes = [
            ("raw", []),
            ("adjusted", ["--reference", str(adjusted_dir / entry["reference"]["path"]), "--backend", "torch"]),
            (candidate, [f"--{candidate}"]),
        ]
        first = index % len(modes)
        for mode, options in modes[first:] + modes[:first]:
            target = output / mode / f"{category}.json"
            target.parent.mkdir(exist_ok=True)
            subprocess.run([
                sys.executable, "-m", "models.cae.benchmark", "--device", "cuda", *precision_options,
                "--root", str(root), "--checkpoint", str(adjusted_dir / entry["checkpoint"]),
                "--output", str(target), *options,
            ], check=True)
        print(f"Benchmarked three scoring methods for {category}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--adjusted-dir", type=Path, default=Path("outputs/cae/adjusted-cae16"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cae/ssim-cae16/benchmarks"))
    args = parser.parse_args()
    run(args.root, args.adjusted_dir, args.output)
