"""PatchCore export layout and read-only validation, independent of PyTorch."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from data_tools.audit import REFERENCE_PATH
from data_tools.preparation import category_image_ids


FIELDS = ("sample_id", "split", "anomaly_score", "map_path")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_folder(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Use a single run name with letters, digits, underscores or hyphens")
    return root / "outputs" / "patchcore" / run_id


def categories_for(category):
    # A missing split file must not silently reduce the scope of an all-category run.
    names = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))["categories"]
    if category == "all":
        return sorted(names)
    if category not in names:
        raise ValueError(f"Unknown MVTec category: {category}")
    return [category]


def image_ids(root, category):
    data = root / "data" / "raw" / "mvtec-ad"
    manifest = root / "splits" / f"{category}.json"
    return {part: category_image_ids(data, manifest, category, part)
            for part in ("train", "validation", "test")}


def map_name(sample_id, split):
    category, _, defect, filename = sample_id.split("/")
    return f"{category}/{split}/{defect}/{Path(filename).stem}.npy"


def export_run(root, run_id, category, export_one, metadata):
    """Reserve once for the entire invocation, including an all-category repeat."""
    output = run_folder(root, run_id)
    names = categories_for(category)
    if output.exists():
        raise FileExistsError(f"Choose a fresh run ID. Already exists: {output}")
    inputs = {name: image_ids(root, name) for name in names}
    output.mkdir(parents=True, exist_ok=False)
    info = dict(metadata(), categories={})
    with (output / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for name in names:
            rows, config = export_one(name, output, inputs[name])
            writer.writerows(rows)
            info["categories"][name] = config
    # An interrupted repeat has no completion manifest and is never reused.
    with (output / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def _file(output, name):
    path = output / name
    if not path.resolve().is_relative_to(output.resolve()) or not path.is_file():
        raise ValueError(f"Missing file or path outside the run: {name}")
    return path


def check_bank(output, category, config, n_train):
    filename = f"{category}_memory_bank.pt"
    if config["memory_bank_filename"] != filename:
        raise ValueError(f"{category}: unexpected bank filename")
    path = _file(output, filename)
    if path.stat().st_size != config["memory_bank_size_bytes"]:
        raise ValueError(f"{category}: memory bank size mismatch")
    if sha256(path) != config["memory_bank_sha256"]:
        raise ValueError(f"{category}: memory bank checksum mismatch")
    full = n_train * 28 * 28
    ratio = config["coreset_ratio"]
    if (not 0 < ratio <= 1 or config["full_training_patch_count"] != full
            or config["memory_bank_patch_count"] != max(1, round(full * ratio))):
        raise ValueError(f"{category}: inconsistent patch counts")


def check_map(output, row):
    sample = row["sample_id"]
    expected = map_name(sample, row["split"])
    if row["map_path"] != expected:
        raise ValueError(f"{sample}: wrong map path")
    heat = np.load(_file(output, expected), allow_pickle=False)
    if heat.shape != (224, 224) or heat.dtype != np.float32:
        raise ValueError(f"{sample}: expected a 224 x 224 float32 map")
    if not np.isfinite(heat).all() or heat.min() < 0:
        raise ValueError(f"{sample}: invalid nearest-neighbor distances")
    # Export uses ten significant decimal digits, including for small scores.
    score = float(row["anomaly_score"])
    if not np.isfinite(score) or score != float(format(float(heat.max()), ".10g")):
        raise ValueError(f"{sample}: score does not match the exported map maximum")


def validate_export(root, run_id, category):
    output = run_folder(root, run_id)
    selected = categories_for(category)
    info = json.loads(_file(output, "run.json").read_text(encoding="utf-8"))
    configs = info["categories"]
    if info["method"] != "PatchCore" or not set(selected).issubset(configs):
        raise ValueError(f"{run_id}: missing category or wrong method")
    if not set(configs).issubset(categories_for("all")):
        raise ValueError(f"{run_id}: unknown category in run.json")
    groups = {cat: {} for cat in configs}
    with _file(output, "predictions.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected PatchCore prediction columns")
        for row in reader:
            sid = row["sample_id"]
            name = sid.split("/")[0]
            if name not in groups or sid in groups[name] or None in row:
                raise ValueError(f"Unexpected or repeated prediction: {sid}")
            groups[name][sid] = row

    total = 0
    for name in selected:
        ids = image_ids(root, name)
        expected = {sid: part for part in ("validation", "test") for sid in ids[part]}
        rows = groups[name]
        if rows.keys() != expected.keys():
            raise ValueError(f"{name}: predictions do not match validation and test IDs")
        check_bank(output, name, configs[name], len(ids["train"]))
        for sid, split in expected.items():
            if rows[sid]["split"] != split:
                raise ValueError(f"{sid}: incorrect split")
            check_map(output, rows[sid])
        total += len(rows)
    return total
