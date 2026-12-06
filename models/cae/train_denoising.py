"""Train matched spatial CAEs with clean or synthetically altered inputs."""

import argparse
import hashlib
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.functional import l1_loss

from .model import BottleCAE
from .train import Settings, _save_checkpoint, fit, load_split

CATEGORIES = ("carpet", "tile")
TRAIN_CORRUPTION_SEED = 4301


class TextureCorruption:
    """Blend local color changes or shifted texture into the original image."""

    def __init__(self, seed, device):
        self.generator = torch.Generator().manual_seed(seed)
        grid = torch.arange(224, device=device)
        self.y, self.x = torch.meshgrid(grid, grid, indexing="ij")

    def __call__(self, images, family="mixed"):
        n = len(images)
        draws = torch.rand(n, 12, generator=self.generator).to(images.device)
        choose, cx, cy, rx, ry, angle, brightness, red, blue, shift_x, shift_y, opacity = (
            draws.unbind(dim=1)
        )
        dx = self.x - (32 + 160 * cx[:, None, None])
        dy = self.y - (32 + 160 * cy[:, None, None])
        theta = angle[:, None, None] * torch.pi
        u = dx * theta.cos() + dy * theta.sin()
        v = dy * theta.cos() - dx * theta.sin()
        major = 8 + 20 * rx[:, None, None]
        minor = 1.5 + 2 * ry[:, None, None] if family == "scratch" else 8 + 20 * ry[:, None, None]
        radius = ((u / major).square() + (v / minor).square()).sqrt()
        alpha = ((1 - radius) / 0.25).clamp(0, 1).unsqueeze(1)
        alpha = alpha * (0.55 + 0.45 * opacity[:, None, None, None])

        magnitude = ((brightness - 0.5).abs() * 0.30 + 0.08) * (brightness - 0.5).sign()
        offset = torch.stack((magnitude + 0.13 * (red - 0.5), magnitude,
                              magnitude + 0.13 * (blue - 0.5)), dim=1)
        color = (images + offset[:, :, None, None]).clamp(0, 1)
        if family in ("mixed", "shift"):
            shifts = [((value - 0.5).sign() * (8 + 32 * (value - 0.5).abs())).long()
                      for value in (shift_x, shift_y)]
            xs = (self.x + shifts[0][:, None, None]).clamp(0, 223)
            ys = (self.y + shifts[1][:, None, None]).clamp(0, 223)
            shifted = images.permute(0, 2, 3, 1)[
                torch.arange(n, device=images.device)[:, None, None], ys, xs
            ].permute(0, 3, 1, 2)
            color = shifted if family == "shift" else torch.where(choose[:, None, None, None] >= 0.625, shifted, color)
        if family == "mixed":
            alpha = alpha * (choose[:, None, None, None] >= 0.25)
        return torch.lerp(images, color, alpha), alpha[:, 0] > 0


def train(root, output, category, variant, device):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    _, training = load_split(root, category, "train")
    _, validation = load_split(root, category, "validation")
    settings = Settings(epochs=100)
    corruption = TextureCorruption(TRAIN_CORRUPTION_SEED, device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    def objective(model, batch, training):
        inputs = corruption(batch)[0] if training else batch
        return l1_loss(model(inputs), batch)

    def log(history, best, _weights):
        row = history[-1]
        if row["epoch"] == 1 or row["epoch"] % 10 == 0:
            print(f"{category} {variant} epoch {row['epoch']:3d} | L1 {row['train_l1']:.5f} "
                  f"| clean validation {row['validation_l1']:.5f} | best {best}", flush=True)

    started = time.perf_counter()
    model, history, best = fit(
        training, validation, settings, device, log, minimum_epochs=settings.epochs,
        model_factory=lambda: BottleCAE(spatial=True), objective=objective if variant == "denoising" else None,
    )
    metadata = {
        "method": "CAE", "category": category, "architecture_id": "spatial-cae4",
        "architecture": "3 stride-2 convolutions; 4x28x28 bottleneck; bilinear decoder",
        "training_variant": variant, "exploratory": True, "settings": asdict(settings), "loss": "L1",
        "corruption_seed": TRAIN_CORRUPTION_SEED if variant == "denoising" else None,
        "checkpoint_selection": "minimum healthy validation RGB L1",
        "score_rule": "mean of the top 502 channel-mean absolute RGB errors",
        "best_epoch": best, "selection_window": len(history),
        "training_images": len(training), "validation_images": len(validation),
        "split_sha256": hashlib.sha256(Path(f"splits/{category}.json").read_bytes()).hexdigest(),
        "source_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (
            "models/cae/train_denoising.py", "models/cae/train.py", "models/cae/model.py", "data_tools/preparation.py",
        )},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "reconstruction_cudnn_tf32": device.type == "cuda", "torch": str(torch.__version__),
        "training_seconds": time.perf_counter() - started,
    }
    _save_checkpoint(output, model.state_dict(), history, metadata)
    print(f"Saved {output} at epoch {best}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", choices=CATEGORIES, required=True)
    parser.add_argument("--variant", choices=("control", "denoising"), default="denoising")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    train(args.root, args.output, args.category, args.variant, torch.device(args.device))
