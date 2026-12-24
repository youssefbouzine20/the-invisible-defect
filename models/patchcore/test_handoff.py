"""Read the published runs. All write scenarios use temporary directories."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from . import handoff


ROOT = Path(__file__).resolve().parents[2]


class HandoffTests(unittest.TestCase):
    def test_published_runs(self):
        for run, category, count in (("bottle-001", "bottle", 125), ("all-001", "all", 2451)):
            with self.subTest(run=run):
                self.assertEqual(handoff.validate_export(ROOT, run, category), count)
                folder = handoff.run_folder(ROOT, run)
                info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(info["seed"], 42)
                self.assertEqual(sorted(info["categories"]), handoff.categories_for(category))
                for config in info["categories"].values():
                    self.assertEqual(config["feature_layers"], ["layer2", "layer3"])
                    self.assertEqual(config["patch_selection"], "deterministic_random")
                    self.assertEqual(config["coreset_ratio"], 0.10)
                    self.assertEqual(config["batch_size"], 16)

    def test_bottle_agreement(self):
        def bottle(run):
            folder = handoff.run_folder(ROOT, run)
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                rows = {row["sample_id"]: (row["split"], float(row["anomaly_score"]),
                                             row["map_path"])
                        for row in csv.DictReader(stream) if row["sample_id"].startswith("bottle/")}
            self.assertEqual(len(rows), 125)
            return info["categories"]["bottle"]["memory_bank_sha256"], rows

        pilot, full = bottle("bottle-001"), bottle("all-001")
        self.assertEqual(pilot, full)
        for sid, (split, _, path) in pilot[1].items():
            self.assertEqual(path, handoff.map_name(sid, split))
            arrays = [np.load(handoff.run_folder(ROOT, run) / path, allow_pickle=False)
                      for run in ("bottle-001", "all-001")]
            self.assertTrue(np.array_equal(*arrays), sid)

    def test_existing_run_refused_before_computation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in ("all-001", "bottle-001", "partial"):
                output = handoff.run_folder(root, run)
                output.mkdir(parents=True)
                marker = output / "predictions.csv"
                marker.write_bytes(b"saved")
                compute = Mock()
                with self.assertRaises(FileExistsError):
                    handoff.export_run(root, run, "bottle", compute, dict)
                compute.assert_not_called()
                self.assertEqual(marker.read_bytes(), b"saved")

    def test_invalid_names(self):
        with TemporaryDirectory() as tmp:
            for name in ("", ".", "..", "a/b", r"a\b", "C:foo"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    handoff.run_folder(Path(tmp), name)
            with self.assertRaises(ValueError):
                handoff.categories_for("../bottle")

    def test_all_categories_share_one_fresh_export(self):
        def fake_export(name, output, ids):
            sid = f"{name}/test/good/000.png"
            return [dict(sample_id=sid, split="test", anomaly_score="1",
                         map_path=handoff.map_name(sid, "test"))], {"category": name}

        with TemporaryDirectory() as tmp, patch.object(handoff, "image_ids", return_value={}):
            folder = handoff.export_run(Path(tmp), "repeat", "all", fake_export, dict)
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                names = [row["sample_id"].split("/")[0] for row in csv.DictReader(stream)]
            self.assertEqual(len(names), 15)
            self.assertEqual(names, handoff.categories_for("all"))
            self.assertEqual(names, list(info["categories"]))

    def test_interrupted_run_cannot_be_reused(self):
        with TemporaryDirectory() as tmp, patch.object(handoff, "image_ids", return_value={}):
            root = Path(tmp)
            failed = Mock(side_effect=RuntimeError("interrupted"))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                handoff.export_run(root, "partial", "bottle", failed, dict)
            self.assertFalse((handoff.run_folder(root, "partial") / "run.json").exists())
            with self.assertRaises(FileExistsError):
                handoff.export_run(root, "partial", "bottle", failed, dict)

    def test_map_must_match_sample_and_score(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(sample_id="grid/test/good/000.png", split="test",
                       map_path="grid/test/good/000.npy", anomaly_score="1")
            path = root / row["map_path"]
            path.parent.mkdir(parents=True)
            heat = np.ones((224, 224), dtype=np.float32)
            np.save(path, heat)
            handoff.check_map(root, row)
            for changes in ({"anomaly_score": "1.2"}, {"map_path": "../wrong.npy"},
                            {"sample_id": "grid/test/good/001.png"}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    handoff.check_map(root, {**row, **changes})
            for invalid in (heat[:20], heat.astype(np.float64), -heat, heat * np.nan):
                np.save(path, invalid)
                with self.assertRaises(ValueError):
                    handoff.check_map(root, row)

    def test_changed_memory_bank_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank = root / "grid_memory_bank.pt"
            bank.write_bytes(b"abcd")
            config = dict(memory_bank_filename=bank.name, memory_bank_size_bytes=4,
                          memory_bank_sha256=handoff.sha256(bank), coreset_ratio=0.1,
                          full_training_patch_count=784, memory_bank_patch_count=78)
            handoff.check_bank(root, "grid", config, 1)
            bank.write_bytes(b"abce")
            with self.assertRaisesRegex(ValueError, "checksum"):
                handoff.check_bank(root, "grid", config, 1)
