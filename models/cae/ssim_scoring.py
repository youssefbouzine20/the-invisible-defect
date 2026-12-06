"""Export and evaluate fixed SSIM anomaly maps from frozen CAE checkpoints."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from data_tools.evaluate import evaluate_category, load_map, load_predictions
from data_tools.preparation import prepare_image

from .export import load_checkpoint
from .model import reconstruction_error

CONFIG = {
    "window_size": 11, "sigma": 1.5, "padding": "reflect", "data_range": 1.0,
    "k1": 0.01, "k2": 0.03, "channel_reduction": "mean of RGB channel dissimilarities",
    "image_pooling": "mean of top 1% rounded up",
}
METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap")


class StructuralError:
    def __init__(self, device):
        self.radius = CONFIG["window_size"] // 2
        offsets = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        gaussian = torch.exp(-0.5 * (offsets / CONFIG["sigma"]).square())
        horizontal = (gaussian / gaussian.sum()).view(1, 1, 1, -1).repeat(15, 1, 1, 1)
        self.horizontal = horizontal.to(device)
        self.vertical = self.horizontal.transpose(-1, -2).contiguous()
        self.c1 = (CONFIG["k1"] * CONFIG["data_range"]) ** 2
        self.c2 = (CONFIG["k2"] * CONFIG["data_range"]) ** 2

    def heatmap(self, image, reconstruction):
        moments = torch.cat((image, reconstruction, image.square(), reconstruction.square(), image * reconstruction), dim=1)
        r = self.radius
        # The local variances subtract nearly equal moments on flat regions.
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            local = F.conv2d(F.pad(moments, (r, r, r, r), mode="reflect"), self.horizontal, groups=15)
            local = F.conv2d(local, self.vertical, groups=15)
        mean_x, mean_y, mean_x2, mean_y2, mean_xy = local.chunk(5, dim=1)
        variance_x = (mean_x2 - mean_x.square()).clamp_min(0)
        variance_y = (mean_y2 - mean_y.square()).clamp_min(0)
        covariance = mean_xy - mean_x * mean_y
        luminance = (2 * mean_x * mean_y + self.c1) / (mean_x.square() + mean_y.square() + self.c1)
        structure = (2 * covariance + self.c2) / (variance_x + variance_y + self.c2)
        return (1 - (luminance * structure).clamp(-1, 1)).mean(dim=1)

    def __call__(self, image, reconstruction):
        heatmap = self.heatmap(image, reconstruction)
        flat = heatmap.flatten(1)
        count = (flat.shape[1] + 99) // 100
        return flat.topk(count, dim=1).values.mean(dim=1), heatmap


@torch.inference_mode()
def run(root, raw_dir, adjusted_dir, output, device):
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    raw = load_predictions(raw_dir)
    adjusted = load_predictions(adjusted_dir)
    if {k: v[0] for k, v in raw.items()} != {k: v[0] for k, v in adjusted.items()}:
        raise ValueError("The baseline exports use different image splits.")
    baseline = json.loads((raw_dir / "run.json").read_text(encoding="utf-8"))
    adjusted_manifest = json.loads((adjusted_dir / "run.json").read_text(encoding="utf-8"))
    archived = json.loads((adjusted_dir / "comparison.json").read_text(encoding="utf-8"))
    categories = baseline["categories"]
    if any(set(c) != set(categories) for c in (archived, adjusted_manifest["categories"],
                                             {name.split("/", 1)[0] for name in raw})):
        raise ValueError("Frozen export categories differ.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    ssim = StructuralError(device)
    with TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "run"
        (bundle / "checkpoints").mkdir(parents=True)
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            for category, entry in sorted(categories.items()):
                checkpoint = raw_dir / entry["checkpoint"]
                checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                if checkpoint_sha != adjusted_manifest["categories"][category]["checkpoint_sha256"]:
                    raise ValueError(f"Frozen checkpoints differ for {category}.")
                model, _ = load_checkpoint(checkpoint, device)
                path = Path("checkpoints") / f"{category}.pt"
                shutil.copyfile(checkpoint, bundle / path)
                entry.update(checkpoint=path.as_posix(), checkpoint_sha256=checkpoint_sha,
                             score_rule="mean of largest 1% of channel-averaged 1 minus local SSIM")
                for name, (split, _, raw_map) in raw.items():
                    if name.split("/", 1)[0] != category:
                        continue
                    image = torch.from_numpy(prepare_image(root / name)).unsqueeze(0).to(device)
                    reconstruction = model(image)
                    residual = reconstruction_error(image, reconstruction)[0].cpu().numpy()
                    np.testing.assert_allclose(residual, load_map(raw_map), atol=1e-5, rtol=3e-4, err_msg=name)
                    score, heatmap = ssim(image, reconstruction)
                    relative = Path("maps") / Path(name).with_suffix(".npy")
                    (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
                    np.save(bundle / relative, heatmap[0].cpu().numpy())
                    writer.writerow([name, split, score.item(), relative.as_posix()])
                print(f"Exported SSIM scores and maps for {category}.", flush=True)
        predictions = load_predictions(bundle)
        comparison = {}
        for category in sorted(categories):
            subset = {k: v for k, v in predictions.items() if k.split("/", 1)[0] == category}
            metrics = evaluate_category(root, category, subset)
            comparison[category] = {
                **{variant: {m: archived[category][variant][m] for m in METRICS} for variant in ("raw", "adjusted")},
                "ssim": {m: metrics[m] for m in METRICS},
            }
            print(f"Evaluated native-resolution SSIM maps for {category}.", flush=True)
        manifest = {
            **baseline, "model": "Frozen CAE with structural dissimilarity scoring",
            "device": str(device), "exploratory": True, "ssim": CONFIG,
            "reconstruction_cudnn_tf32": device.type == "cuda",
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
            "baseline_run": raw_dir.name, "adjusted_run": adjusted_dir.name,
            "prediction_count": len(predictions),
            "scoring_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        for filename, value in (("comparison.json", comparison), ("run.json", manifest)):
            (bundle / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/cae/reference-cae16"))
    parser.add_argument("--adjusted-dir", type=Path, default=Path("outputs/cae/adjusted-cae16"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cae/ssim-cae16"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch could not find it.")
    run(args.root, args.raw_dir, args.adjusted_dir, args.output, torch.device(args.device))
