"""Validate VAE repeat inputs and reserve fresh export destinations."""

import re
from pathlib import Path

from data_tools.preparation import category_image_ids


def new_run(root, run_id):
    """A run is a single new directory. Never reuse even an empty one."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Choose a run ID with letters, digits, hyphens or underscores.")
    dest = Path(root) / run_id
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def categories_for(spec, allowed):
    if spec.strip().lower() == "all":
        return list(allowed)
    names = [part.strip() for part in spec.split(",")]
    if len(names) != len(set(names)) or any(name not in allowed for name in names):
        raise ValueError(f"Unknown, empty or repeated category in {spec!r}")
    return names


def checkpoint_file(root, category):
    path = Path(root) / category / f"best_vae_{category}.pth"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def split_ids(root, splits_dir, category):
    manifest = Path(splits_dir) / f"{category}.json"
    return tuple(category_image_ids(Path(root), manifest, category, part)
                 for part in ("train", "validation"))


def official_samples(root, category):
    """Only normal test images may have no mask."""
    root = Path(root)
    # The shared test branch checks official per-defect counts independently of splits.
    ids = category_image_ids(root, None, category, "test")
    samples = []
    for sid in ids:
        image = root / sid
        defect = image.parent.name
        mask = None
        if defect != "good":
            mask = root / category / "ground_truth" / defect / f"{image.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(mask)
        samples.append({
            "sample_id": sid,
            "img_path": str(image),
            "mask_path": str(mask) if mask else None,
            "defect_type": defect,
            "label": int(defect != "good"),
        })
    return samples
