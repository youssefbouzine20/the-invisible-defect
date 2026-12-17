import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data_tools.preparation import category_image_ids, prepare_image


MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class PatchCoreFeatureExtractor(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()
        self.to(device)

    def forward(self, images):
        features = self.relu(self.bn1(self.conv1(images)))
        features = self.maxpool(features)
        features = self.layer1(features)
        layer2 = self.layer2(features)
        layer3 = self.layer3(layer2)
        layer3 = F.interpolate(
            layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat((layer2, layer3), dim=1)


def prepare_torch_batch(images, device):
    batch = torch.from_numpy(np.stack(images)).to(device)
    mean = MEAN.to(device)
    std = STD.to(device)
    return (batch - mean) / std


def extract_patches(extractor, image_ids, dataset_root, device, batch_size=16):
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not image_ids:
        raise ValueError("Cannot extract patches from an empty image split")
    patch_batches = []
    for start in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[start:start + batch_size]
        batch_images = [
            prepare_image(dataset_root / sample_id) for sample_id in batch_ids
        ]
        batch = prepare_torch_batch(batch_images, device)
        with torch.inference_mode():
            features = extractor(batch)
        spatial = features.flatten(2).transpose(1, 2)
        patch_batches.append(spatial.cpu())
    return torch.cat(patch_batches, dim=0).reshape(-1, patch_batches[0].shape[-1])


def deterministic_coreset(patches, target_count, seed):
    if patches.ndim != 2 or patches.shape[0] == 0:
        raise ValueError("patches must be a non-empty 2D tensor")
    if target_count < 1:
        raise ValueError("target_count must be at least 1")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    target_count = min(target_count, patches.shape[0])
    indices = torch.randperm(patches.shape[0], generator=generator)[:target_count]
    return patches[indices].contiguous()


def nearest_distances(memory_bank, patches, device, chunk_size=4096):
    bank = memory_bank.to(device)
    distances = []
    patches = patches.to(device)
    with torch.inference_mode():
        for start in range(0, patches.shape[0], chunk_size):
            chunk = patches[start:start + chunk_size]
            squared = (
                chunk.square().sum(dim=1, keepdim=True)
                + bank.square().sum(dim=1).unsqueeze(0)
                - 2 * chunk @ bank.T
            ).clamp_min_(0)
            distances.append(squared.sqrt().min(dim=1).values.cpu())
    return torch.cat(distances)


def score_image(extractor, image_id, dataset_root, memory_bank, device):
    image = prepare_image(dataset_root / image_id)
    batch = prepare_torch_batch([image], device)
    with torch.inference_mode():
        features = extractor(batch)
    grid_size = features.shape[-1]
    patches = features.flatten(2).transpose(1, 2).squeeze(0)
    distances = nearest_distances(memory_bank, patches, device)
    heatmap_low = distances.reshape(grid_size, grid_size).unsqueeze(0).unsqueeze(0)
    heatmap = F.interpolate(
        heatmap_low, size=(224, 224), mode="bilinear", align_corners=False
    ).squeeze().to(torch.float32)
    heatmap_np = heatmap.cpu().numpy()
    score = float(np.max(heatmap_np))
    if not np.isfinite(score) or not np.all(np.isfinite(heatmap_np)):
        raise RuntimeError(f"Non-finite PatchCore result for {image_id}")
    return score, heatmap_np


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_folder(run_id):
    return PROJECT_ROOT / "outputs" / "patchcore" / run_id


def export_category(category, run_id, device_name, seed=42, coreset_ratio=0.10,
                    batch_size=16):
    if not 0 < coreset_ratio <= 1:
        raise ValueError("coreset_ratio must be in (0, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a single directory name")
    dataset_root = PROJECT_ROOT / "data" / "raw" / "mvtec-ad"
    manifest_path = PROJECT_ROOT / "splits" / f"{category}.json"
    output = run_folder(run_id)
    output.mkdir(parents=True, exist_ok=True)

    train_ids = category_image_ids(dataset_root, manifest_path, category, "train")
    validation_ids = category_image_ids(
        dataset_root, manifest_path, category, "validation"
    )
    test_ids = category_image_ids(dataset_root, manifest_path, category, "test")
    if len(train_ids) + len(validation_ids) != len(set(train_ids + validation_ids)):
        raise RuntimeError("Training and validation IDs overlap")

    device = torch.device(device_name)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    extractor = PatchCoreFeatureExtractor(device)

    fit_started = time.perf_counter()
    full_patches = extract_patches(
        extractor, train_ids, dataset_root, device, batch_size
    )
    target_count = max(1, round(full_patches.shape[0] * coreset_ratio))
    memory_bank = deterministic_coreset(full_patches, target_count, seed)
    fit_seconds = time.perf_counter() - fit_started

    memory_path = output / f"{category}_memory_bank.pt"
    torch.save(
        {
            "memory_bank": memory_bank,
            "category": category,
            "backbone": "torchvision.resnet18.IMAGENET1K_V1",
            "feature_layers": ["layer2", "layer3"],
            "patch_selection": "deterministic_random",
            "seed": seed,
            "coreset_ratio": coreset_ratio,
            "patch_count": memory_bank.shape[0],
            "scoring": "bilinear upsample of per-patch nearest-memory distance; max",
        },
        memory_path,
    )

    predictions_path = output / "predictions.csv"
    new_rows = []
    inference_started = time.perf_counter()
    for split_name, split_ids in (
        ("validation", validation_ids),
        ("test", test_ids),
    ):
        for sample_id in split_ids:
            score, heatmap = score_image(
                extractor, sample_id, dataset_root, memory_bank, device
            )
            sample_parts = Path(sample_id).parts
            subtype_and_name = Path(*sample_parts[2:])
            relative_map = (
                Path(category)
                / split_name
                / subtype_and_name.with_suffix(".npy")
            )
            map_path = output / relative_map
            map_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(map_path, heatmap.astype(np.float32), allow_pickle=False)
            new_rows.append({
                "sample_id": sample_id,
                "split": split_name,
                "anomaly_score": format(score, ".10g"),
                "map_path": relative_map.as_posix(),
            })
    inference_seconds = time.perf_counter() - inference_started

    # Keep completed categories in a shared run and replace only this category on rerun.
    existing_rows = []
    if predictions_path.is_file():
        with predictions_path.open(newline="", encoding="utf-8") as stream:
            existing_rows = [
                row for row in csv.DictReader(stream)
                if not row.get("sample_id", "").startswith(f"{category}/")
            ]
    fieldnames = ["sample_id", "split", "anomaly_score", "map_path"]
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerows(new_rows)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_json_path = output / "run.json"
    run_data = {}
    if run_json_path.exists():
        run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
    run_data.update({
        "method": "PatchCore",
        "git_commit": git_commit(),
        "source_file": "models/patchcore/patchcore.py",
        "source_sha256": sha256(Path(__file__).resolve()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "numpy": np.__version__,
        "device": str(device),
        "platform": platform.platform(),
        "hardware": (torch.cuda.get_device_name(device) if device.type == "cuda"
                     else platform.processor() or "CPU (processor name unavailable)"),
        "seed": seed,
        "categories": run_data.get("categories", {}),
    })
    run_data["categories"][category] = {
        "split_version": manifest["version"],
        "split_seed": manifest["seed"],
        "backbone_weights": "torchvision ResNet18_Weights.IMAGENET1K_V1",
        "framework": "custom PyTorch implementation; Anomalib is not used",
        "feature_layers": ["layer2", "layer3"],
        "feature_descriptor": "concatenated layer2 (128 channels) and bilinearly resized layer3 (256 channels); 384 channels per 28x28 grid location",
        "input": "224x224 RGB, ImageNet normalization",
        "patch_construction": "one descriptor per spatial grid location; no local neighborhood aggregation",
        "patch_selection": "deterministic_random",
        "coreset_ratio": coreset_ratio,
        "coreset_algorithm": "uniform random sampling without replacement; not greedy k-center",
        "memory_bank_filename": memory_path.name,
        "memory_bank_sha256": sha256(memory_path),
        "memory_bank_size_bytes": memory_path.stat().st_size,
        "full_training_patch_count": int(full_patches.shape[0]),
        "memory_bank_patch_count": memory_bank.shape[0],
        "scoring_rule": "per-patch nearest-memory Euclidean distance; bilinear upsample to 224x224; image score is map maximum",
        "original_patchcore_differences": [
            "no locally aggregated patch features",
            "random subset instead of greedy approximate k-center coreset",
            "maximum patch distance instead of original image-level reweighting",
            "custom exact distance calculation instead of Anomalib",
        ],
        "batch_size": batch_size,
        "fit_seconds_including_patch_extraction": round(fit_seconds, 6),
        "export_inference_seconds_including_image_preparation": round(inference_seconds, 6),
        "seconds_per_exported_image": round(inference_seconds / (len(validation_ids) + len(test_ids)), 6),
    }
    run_json_path.write_text(json.dumps(run_data, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {category}: {len(validation_ids) + len(test_ids)} rows")
    return output


def validate_export(run_id, category):
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a single directory name")
    output = run_folder(run_id)
    predictions_path = output / "predictions.csv"
    run_json_path = output / "run.json"
    if not predictions_path.is_file() or not run_json_path.is_file():
        raise RuntimeError(f"Incomplete run folder: {output}")
    with predictions_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    dataset_root = PROJECT_ROOT / "data" / "raw" / "mvtec-ad"
    if category == "all":
        categories = sorted(
            path.stem for path in (PROJECT_ROOT / "splits").glob("*.json")
        )
        unexpected = {
            row["sample_id"].split("/")[0] for row in rows
        } - set(categories)
        if unexpected:
            raise RuntimeError(f"Unknown categories in predictions: {sorted(unexpected)}")
    else:
        categories = [category]
    total = 0
    for current in categories:
        manifest_path = PROJECT_ROOT / "splits" / f"{current}.json"
        validation_ids = category_image_ids(
            dataset_root, manifest_path, current, "validation"
        )
        test_ids = category_image_ids(dataset_root, manifest_path, current, "test")
        expected = validation_ids + test_ids
        category_rows = [
            row for row in rows
            if row["sample_id"].startswith(f"{current}/")
        ]
        actual = [row["sample_id"] for row in category_rows]
        if len(category_rows) != len(expected) or len(actual) != len(set(actual)):
            raise RuntimeError(
                f"{current}: expected {len(expected)} unique rows, found {len(category_rows)}"
            )
        if set(actual) != set(expected):
            raise RuntimeError(
                f"{current}: prediction IDs do not match the saved split and test set"
            )
        expected_split = {sample_id: "validation" for sample_id in validation_ids}
        expected_split.update({sample_id: "test" for sample_id in test_ids})
        for row in category_rows:
            if row["split"] != expected_split[row["sample_id"]]:
                raise RuntimeError(f"Incorrect split for {row['sample_id']}")
            score = float(row["anomaly_score"])
            if not np.isfinite(score):
                raise RuntimeError(f"Non-finite score for {row['sample_id']}")
            relative_map = Path(row["map_path"])
            map_path = (output / relative_map).resolve()
            if not map_path.is_relative_to(output.resolve()):
                raise RuntimeError(f"Map path escapes the run folder: {row['map_path']}")
            if not map_path.is_file():
                raise RuntimeError(f"Missing map: {row['map_path']}")
            heatmap = np.load(map_path, allow_pickle=False)
            if heatmap.shape != (224, 224) or heatmap.dtype != np.float32:
                raise RuntimeError(f"Invalid map: {row['map_path']}")
            if not np.isfinite(heatmap).all():
                raise RuntimeError(f"Non-finite map: {row['map_path']}")
        run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
        category_config = run_data.get("categories", {}).get(current)
        if not category_config:
            raise RuntimeError(f"Missing {current} configuration in run.json")
        memory_path = output / category_config["memory_bank_filename"]
        if not memory_path.is_file():
            raise RuntimeError(f"Missing memory bank: {memory_path.name}")
        if sha256(memory_path) != category_config.get("memory_bank_sha256"):
            raise RuntimeError(f"Memory bank checksum mismatch: {memory_path.name}")
        print(f"Validated {current}: {len(category_rows)} predictions and heatmaps")
        total += len(category_rows)
    print(f"Validated {total} predictions and heatmaps in {output}")


def parser():
    result = argparse.ArgumentParser(description="PatchCore for MVTec AD")
    subparsers = result.add_subparsers(dest="command", required=True)

    all_parser = subparsers.add_parser("all", help="train and export one or all categories")
    all_parser.add_argument("--category", default="bottle", help="MVTec category name or 'all'")
    all_parser.add_argument("--run-id", required=True)
    all_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    all_parser.add_argument("--seed", type=int, default=42)
    all_parser.add_argument("--coreset-ratio", type=float, default=0.10)
    all_parser.add_argument("--batch-size", type=int, default=16)

    validate_parser = subparsers.add_parser("validate", help="validate an export")
    validate_parser.add_argument("--run-id", required=True)
    validate_parser.add_argument("--category", default="bottle", help="MVTec category name or 'all'")
    return result


def main():
    args = parser().parse_args()
    if args.command == "all":
        if args.category == "all":
            categories = sorted(
                path.stem for path in (PROJECT_ROOT / "splits").glob("*.json")
            )
        else:
            categories = [args.category]
        for category in categories:
            print(f"\n=== PatchCore: {category} ===")
            export_category(
                category,
                args.run_id,
                args.device,
                seed=args.seed,
                coreset_ratio=args.coreset_ratio,
                batch_size=args.batch_size,
            )
    else:
        validate_export(args.run_id, args.category)


if __name__ == "__main__":
    main()
