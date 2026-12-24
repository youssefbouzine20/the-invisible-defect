"""CPU-only checks for the VAE handoff. No training or model imports."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import handoff


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "mvtec-ad"
SPLITS = ROOT / "splits"


class HandoffTests(unittest.TestCase):
    def test_repeat_never_reuses_an_existing_directory(self):
        with TemporaryDirectory() as tmp:
            for name in ("run-01", "run-all15", "vae-repeat-01"):
                folder = handoff.new_run(tmp, name)
                marker = folder / "predictions.csv"
                marker.write_bytes(b"original")
                with self.assertRaises(FileExistsError):
                    handoff.new_run(tmp, name)
                self.assertEqual(marker.read_bytes(), b"original")

    def test_invalid_run_names(self):
        with TemporaryDirectory() as tmp:
            for name in ("", ".", "..", "/tmp", "one/two", r"one\two", "C:tmp"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    handoff.new_run(tmp, name)

    def test_category_selection(self):
        allowed = ["bottle", "grid"]
        self.assertEqual(handoff.categories_for("all", allowed), allowed)
        self.assertEqual(handoff.categories_for("grid, bottle", allowed), allowed[::-1])
        for spec in ("", "bottle,", "grid,grid", "../grid", "missing"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                handoff.categories_for(spec, allowed)

    def test_checkpoint_required(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                handoff.checkpoint_file(tmp, "bottle")
            path = Path(tmp) / "bottle" / "best_vae_bottle.pth"
            path.parent.mkdir()
            path.touch()
            self.assertEqual(handoff.checkpoint_file(tmp, "bottle"), path)

    def test_missing_or_changed_manifest(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                handoff.split_ids(DATA, tmp, "bottle")
            manifest = json.loads((SPLITS / "bottle.json").read_text(encoding="utf-8"))
            manifest["validation"][0] = manifest["train"][0]
            (Path(tmp) / "bottle.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.split_ids(DATA, tmp, "bottle")

    def test_missing_defect_mask(self):
        ids = ["bottle/test/good/000.png", "bottle/test/broken_small/000.png"]
        with TemporaryDirectory() as tmp, patch.object(handoff, "category_image_ids", return_value=ids):
            with self.assertRaises(FileNotFoundError):
                handoff.official_samples(tmp, "bottle")
            mask = Path(tmp) / "bottle" / "ground_truth" / "broken_small" / "000_mask.png"
            mask.parent.mkdir(parents=True)
            mask.touch()
            good, bad = handoff.official_samples(tmp, "bottle")
            self.assertIsNone(good["mask_path"])
            self.assertEqual(bad["mask_path"], str(mask))

    def test_all_shared_splits_and_mask_paths(self):
        files = sorted(SPLITS.glob("*.json"))
        self.assertEqual(len(files), 15)
        train, validation, test, masks = [], [], [], []
        for file in files:
            fitting, val = handoff.split_ids(DATA, SPLITS, file.stem)
            train.extend(fitting)
            validation.extend(val)
            for row in handoff.official_samples(DATA, file.stem):
                test.append(row["sample_id"])
                if row["label"]:
                    masks.append(row["mask_path"])
        self.assertEqual(tuple(map(len, (train, validation, test, masks))), (2903, 726, 1725, 1258))
        self.assertEqual(len(set(train + validation + test)), 5354)
        self.assertEqual(len(set(masks)), 1258)
