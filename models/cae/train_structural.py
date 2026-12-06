"""Train the matched L1 and L1 + SSIM Carpet CAEs."""

import argparse
import hashlib
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.functional import l1_loss

from .ssim_scoring import CONFIG, StructuralError
from .train import Settings, _save_checkpoint, fit, load_split

SSIM_WEIGHT = 0.5


def train(root, output, settings, device):
    output.mkdir(parents=True, exist_ok=False)
    _, training = load_split(root, "carpet", "train")
    _, validation = load_split(root, "carpet", "validation")
    structural = StructuralError(device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    def hybrid_objective(model, batch, training):
        reconstruction = model(batch)
        rgb_loss = l1_loss(reconstruction, batch)
        if training:
            return rgb_loss + SSIM_WEIGHT * structural.heatmap(batch, reconstruction).mean()
        return rgb_loss

    metadata = {
        "method": "CAE", "category": "carpet", "exploratory": True,
        "architecture": "4 stride-2 convolutions; 16x14x14 bottleneck; bilinear decoder",
        "settings": asdict(settings), "checkpoint_selection": "minimum healthy validation RGB L1",
        "score_rule": "mean of the top 502 channel-mean absolute RGB errors",
        "training_images": len(training), "validation_images": len(validation),
        "split_sha256": hashlib.sha256(Path("splits/carpet.json").read_bytes()).hexdigest(),
        "source_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (
            "models/cae/train_structural.py", "models/cae/train.py", "models/cae/model.py",
            "models/cae/ssim_scoring.py", "data_tools/preparation.py",
        )},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "reconstruction_cudnn_tf32": device.type == "cuda",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__)},
    }
    for name, objective, weight in (("l1", None, 0.0), ("hybrid", hybrid_objective, SSIM_WEIGHT)):
        started = time.perf_counter()

        def log(history, best_epoch, _weights, name=name):
            row = history[-1]
            if row["epoch"] == 1 or row["epoch"] % 5 == 0:
                print(f"{name} epoch {row['epoch']:3d} | training objective {row['train_objective']:.6f} "
                      f"| healthy validation L1 {row['validation_l1']:.6f} | best {best_epoch}", flush=True)

        model, history, best_epoch = fit(training, validation, settings, device, log,
                                        minimum_epochs=settings.epochs, objective=objective,
                                        train_loss_key="train_objective")
        checkpoint = output / f"{name}.pt"
        _save_checkpoint(checkpoint, model.state_dict(), history, {
            **metadata, "loss": "L1 + 0.5 * (1 - SSIM)" if weight else "L1",
            "ssim_weight": weight, "ssim": {k: v for k, v in CONFIG.items() if k != "image_pooling"} if weight else None,
            "best_epoch": best_epoch, "selection_window": len(history),
            "training_seconds": time.perf_counter() - started,
        })
        print(f"Saved {name} epoch {best_epoch} of {len(history)} to {checkpoint}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    train(args.root, args.output, Settings(epochs=args.epochs), torch.device(args.device))
