"""Train the masked-inpainting CAE on the frozen healthy Carpet split."""

import argparse
import hashlib
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .inpainting import PHASES, TILE_SIZE, MaskedReconstruction
from .train import Settings, _save_checkpoint, fit, load_split


def train(root, checkpoint, settings, device):
    if checkpoint.exists():
        raise FileExistsError(f"Choose a new checkpoint path: {checkpoint}")
    training_ids, training = load_split(root, "carpet", "train")
    validation_ids, validation = load_split(root, "carpet", "validation")
    fill = training.mean(dim=(0, 2, 3)).tolist()
    masked = MaskedReconstruction(fill, device, settings.seed)
    started = time.perf_counter()

    def log(history, best_epoch, _weights):
        current = history[-1]
        if current["epoch"] == 1 or current["epoch"] % 5 == 0:
            print(f"Epoch {current['epoch']:3d} | train {current['train_l1']:.6f} | "
                  f"validation {current['validation_l1']:.6f} | best {best_epoch}", flush=True)

    model, history, best_epoch = fit(training, validation, settings, device, log, objective=masked.loss)
    sources = [Path(__file__).with_name(name) for name in ("train_inpainting.py", "train.py", "inpainting.py", "model.py")]
    metadata = {
        "method": "Masked-inpainting CAE", "category": "carpet", "settings": asdict(settings),
        "seed": settings.seed, "best_epoch": best_epoch, "selection_window": len(history),
        "training_images": len(training_ids), "validation_images": len(validation_ids),
        "split_sha256": hashlib.sha256(Path("splits/carpet.json").read_bytes()).hexdigest(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "loss": "mean absolute RGB error on hidden pixels",
        "architecture": "4 stride-2 convolutions; 16x14x14 bottleneck; bilinear decoder",
        "score_rule": "mean of largest 502 channel-mean absolute errors from hidden pixels",
        "mask_fill_rgb": fill, "mask_tile_size": TILE_SIZE, "mask_phases": PHASES,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "reconstruction_cudnn_tf32": bool(torch.backends.cudnn.allow_tf32) if device.type == "cuda" else False,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "training_seconds": time.perf_counter() - started,
    }
    _save_checkpoint(checkpoint, model.state_dict(), history, metadata)
    print(f"Saved epoch {best_epoch} of {len(history)} to {checkpoint}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    train(args.root, args.checkpoint, Settings(epochs=args.epochs), torch.device(args.device))
