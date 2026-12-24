"""Train a fresh CAE per category and export a combined run."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .export import export_many
from .split_manifest import require_split
from .train import Settings, train


def run_categories(root, categories, settings, device, checkpoint_dir, run_dir):
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory: {run_dir}")
    checkpoints = []
    for category in categories:
        checkpoint = checkpoint_dir / f"{category}.pt"
        if checkpoint.exists():
            metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)["metadata"]
            manifest = Path("splits") / f"{category}.json"
            expected = {
                "category": category, "settings": asdict(settings), "device": str(device),
            }
            require_split(manifest, metadata.get("split_sha256"))
            if any(metadata.get(name) != value for name, value in expected.items()):
                raise ValueError(f"Existing checkpoint does not match this run: {checkpoint}")
            print(f"Reusing {checkpoint}", flush=True)
        else:
            train(root, category, settings, device, checkpoint)
        checkpoints.append(checkpoint)
    return export_many(root, checkpoints, run_dir, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    available = sorted(path.stem for path in Path("splits").glob("*.json"))
    parser.add_argument("--categories", nargs="+", choices=[*available, "all"], required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but this PyTorch environment cannot access it.")
    if "all" in args.categories and args.categories != ["all"]:
        parser.error("Use 'all' on its own.")
    categories = available if args.categories == ["all"] else list(dict.fromkeys(args.categories))
    count = run_categories(args.root, categories, Settings(epochs=args.epochs), torch.device(args.device),
                           args.checkpoint_dir, args.run_dir)
    print(f"Exported {count} predictions across {len(categories)} categories to {args.run_dir}")
