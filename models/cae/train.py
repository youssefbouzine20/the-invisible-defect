"""Train a category-specific CAE on the shared normal-image splits."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import PIL
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_tools.preparation import category_image_ids, prepare_image

from .model import BottleCAE


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 0.001
    patience: int = 12


def load_split(root, category, split):
    manifest = Path("splits") / f"{category}.json"
    ids = category_image_ids(root, manifest, category, split)
    images = torch.from_numpy(np.stack([prepare_image(root / name) for name in ids]))
    return ids, images


def fit(train_images, validation_images, settings, device, on_epoch=None, minimum_epochs=1, *,
        objective=None, train_loss_key="train_l1", model_factory=BottleCAE):
    """Fit on train_images and retain weights with the lowest validation L1."""
    if min(settings.epochs, settings.patience, settings.batch_size) < 1:
        raise ValueError("Epochs, patience and batch size must be positive.")
    torch.manual_seed(settings.seed)
    model = model_factory().to(device, memory_format=torch.channels_last)
    train_batches = DataLoader(train_images, settings.batch_size, shuffle=True,
                               generator=torch.Generator().manual_seed(settings.seed))
    validation_batches = DataLoader(validation_images, settings.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    loss_fn = nn.L1Loss()
    if objective is None:
        def objective(model, batch, training):
            return loss_fn(model(batch), batch)
    best_loss = math.inf
    history = []
    for epoch in range(1, settings.epochs + 1):
        model.train()
        train_error = 0.0
        for batch in train_batches:
            batch = batch.to(device, memory_format=torch.channels_last)
            optimizer.zero_grad()
            loss = objective(model, batch, training=True)
            loss.backward()
            optimizer.step()
            train_error += loss.item() * len(batch)

        model.eval()
        validation_error = 0.0
        with torch.inference_mode():
            for batch in validation_batches:
                batch = batch.to(device, memory_format=torch.channels_last)
                validation_error += objective(model, batch, training=False).item() * len(batch)
        train_loss = train_error / len(train_images)
        validation_loss = validation_error / len(validation_images)
        if not all(map(math.isfinite, (train_loss, validation_loss))):
            raise ValueError(f"Non-finite reconstruction loss at epoch {epoch}")
        history.append({"epoch": epoch, train_loss_key: train_loss, "validation_l1": validation_loss})
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch is not None:
            on_epoch(history, best_epoch, best_weights)
        if epoch >= minimum_epochs and epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_weights)
    return model.eval(), history, best_epoch


def train(root, category, settings, device, checkpoint, reference_checkpoint=None):
    for path in (checkpoint, reference_checkpoint):
        if path is not None and path.exists():
            raise FileExistsError(f"Choose a new checkpoint path: {path}")
    if reference_checkpoint is not None and (
        settings.epochs < 20 or checkpoint.resolve() == reference_checkpoint.resolve()
    ):
        raise ValueError("The epoch-20 comparison needs at least 20 epochs and a separate checkpoint path.")
    _, training = load_split(root, category, "train")
    _, validation = load_split(root, category, "validation")
    manifest = Path("splits") / f"{category}.json"
    sources = [Path(__file__), Path(__file__).with_name("model.py"), Path("data_tools/preparation.py")]
    metadata = {
        "method": "CAE", "category": category, "settings": asdict(settings),
        "seed": settings.seed, "loss": "mean absolute error",
        "split_version": json.loads(manifest.read_text())["version"],
        "split_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "Pillow": PIL.__version__},
        "device": str(device), "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "architecture": "4 stride-2 convolutions; 16x14x14 bottleneck; bilinear decoder",
        "score_rule": "mean of largest 1% (rounded up) of channel-mean absolute residuals",
    }
    started = time.perf_counter()

    def save_progress(history, best_epoch, best_weights):
        latest = history[-1]
        if len(history) == 1 or len(history) % 5 == 0:
            print(f"{category} epoch {len(history):3d} | train {latest['train_l1']:.5f} "
                  f"| validation {latest['validation_l1']:.5f}", flush=True)
        if reference_checkpoint is not None and len(history) == 20:
            _save_checkpoint(reference_checkpoint, best_weights, history, {
                **metadata, "best_epoch": best_epoch, "selection_window": 20,
                "training_seconds": time.perf_counter() - started,
            })

    model, history, best_epoch = fit(training, validation, settings, device, save_progress,
                                    minimum_epochs=20 if reference_checkpoint else 1)
    _save_checkpoint(checkpoint, model.state_dict(), history, {
        **metadata, "best_epoch": best_epoch, "selection_window": len(history),
        "training_seconds": time.perf_counter() - started,
    })
    return model, history, best_epoch


def _save_checkpoint(checkpoint, weights, history, metadata):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save({"weights": weights, "metadata": metadata, "history": history}, temporary)
        # Publish only complete files and preserve any checkpoint created concurrently.
        if os.name == "nt":
            temporary.rename(checkpoint)  # Windows refuses to replace an existing file.
        else:
            os.link(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--epochs", type=int, default=Settings.epochs)
    parser.add_argument("--reference-checkpoint", type=Path, help="Also save the best checkpoint through epoch 20")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but this PyTorch environment cannot access it.")
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    _, history, best = train(args.root, args.category, Settings(epochs=args.epochs), device,
                             args.checkpoint, args.reference_checkpoint)
    print(f"Saved epoch {best} of {len(history)} to {args.checkpoint}")
