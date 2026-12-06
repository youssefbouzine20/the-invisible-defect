"""Train a 4 x 28 x 28 Carpet CAE with the matched L1 recipe."""

import argparse
import hashlib
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .model import BottleCAE
from .train import Settings, _save_checkpoint, fit, load_split


def train(root, output, device):
    output.mkdir(parents=True, exist_ok=False)
    _, training = load_split(root, "carpet", "train")
    _, validation = load_split(root, "carpet", "validation")
    settings = Settings(epochs=100)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    def log(history, best_epoch, _weights):
        row = history[-1]
        if row["epoch"] == 1 or row["epoch"] % 5 == 0:
            print(f"Spatial epoch {row['epoch']:3d} | L1 {row['train_l1']:.6f} "
                  f"| validation {row['validation_l1']:.6f} | best {best_epoch}", flush=True)

    started = time.perf_counter()
    model, history, best = fit(training, validation, settings, device, log,
                               minimum_epochs=100, model_factory=lambda: BottleCAE(spatial=True))
    metadata = {
        "method": "CAE", "category": "carpet", "architecture_id": "spatial-cae4",
        "architecture": "3 stride-2 convolutions; 4x28x28 bottleneck; bilinear decoder",
        "exploratory": True, "settings": asdict(settings), "loss": "L1",
        "checkpoint_selection": "minimum healthy validation RGB L1",
        "score_rule": "mean of the top 502 channel-mean absolute RGB errors",
        "best_epoch": best, "selection_window": len(history),
        "training_images": len(training), "validation_images": len(validation),
        "split_sha256": hashlib.sha256(Path("splits/carpet.json").read_bytes()).hexdigest(),
        "source_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (
            "models/cae/train_spatial.py", "models/cae/train.py",
            "models/cae/model.py", "data_tools/preparation.py",
        )},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "reconstruction_cudnn_tf32": device.type == "cuda", "torch": str(torch.__version__),
        "training_seconds": time.perf_counter() - started,
    }
    _save_checkpoint(output / "spatial.pt", model.state_dict(), history, metadata)
    print(f"Saved epoch {best} of {len(history)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    train(args.root, args.output, torch.device(args.device))
