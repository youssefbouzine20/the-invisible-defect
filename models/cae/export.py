"""Export frozen predictions and a reloadable checkpoint for the team evaluator."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data_tools.preparation import category_image_ids, prepare_image

from .inpainting import from_metadata
from .model import BottleCAE, predict


def load_checkpoint(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BottleCAE(spatial=saved["metadata"].get("architecture_id") == "spatial-cae4")
    model.load_state_dict(saved["weights"])
    return model.to(device).eval(), saved


def export(root, checkpoint, run_dir, device):
    """Publish a complete single-category run under a fresh directory."""
    return export_many(root, [checkpoint], run_dir, device)


def export_many(root, checkpoints, run_dir, device):
    """Combine frozen category checkpoints into a single team handoff."""
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory: {run_dir}")
    if not checkpoints:
        raise ValueError("Supply at least one checkpoint.")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as staging:
        bundle = Path(staging) / "run"
        bundle.mkdir()
        count = 0
        categories = {}
        with (bundle / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "split", "anomaly_score", "map_path"])
            for checkpoint in checkpoints:
                model, saved = load_checkpoint(checkpoint, device)
                metadata = saved["metadata"]
                category = metadata["category"]
                if category in categories:
                    raise ValueError(f"Multiple checkpoints provided for {category}")
                manifest = Path("splits") / f"{category}.json"
                if hashlib.sha256(manifest.read_bytes()).hexdigest() != metadata["split_sha256"]:
                    raise ValueError(f"The {category} split manifest has changed since training.")
                masked = from_metadata(metadata, device)
                count += _export_category(root, bundle, writer, model, category, manifest, device, masked)
                path = Path("checkpoint.pt") if len(checkpoints) == 1 else Path("checkpoints") / f"{category}.pt"
                (bundle / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(checkpoint, bundle / path)
                categories[category] = {**metadata, "checkpoint": path.as_posix()}

        commits = sorted({entry["git_commit"] for entry in categories.values() if entry.get("git_commit")})
        run = {
            "model": "CAE", "git_commit": commits[0] if len(commits) == 1 else None,
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
            "device": str(device), "categories": categories,
            "prediction_count": count,
        }
        (bundle / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        bundle.rename(run_dir)
    return count


@torch.inference_mode()
def _export_category(root, bundle, writer, model, category, manifest, device, masked=None):
    count = 0
    score_image = predict if masked is None else masked.score
    for split in ("validation", "test"):
        for sample_id in category_image_ids(root, manifest, category, split):
            image = torch.from_numpy(prepare_image(root / sample_id)).unsqueeze(0)
            scores, maps = score_image(model, image.to(device))
            score = scores.item()
            heatmap = maps[0].cpu().numpy()
            if heatmap.shape != (224, 224) or heatmap.dtype != np.float32:
                raise ValueError(f"Invalid heatmap format for {sample_id}")
            if not np.isfinite(score) or not np.isfinite(heatmap).all():
                raise ValueError(f"Non-finite prediction for {sample_id}")
            path = Path("maps") / Path(sample_id).with_suffix(".npy")
            (bundle / path).parent.mkdir(parents=True, exist_ok=True)
            np.save(bundle / path, heatmap)
            writer.writerow([sample_id, split, score, path.as_posix()])
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    count = export_many(args.root, args.checkpoint, args.run_dir, device)
    print(f"Exported {count} predictions to {args.run_dir}")
