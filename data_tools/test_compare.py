"""Checks for the shared five-score comparison."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .compare import cutoff, detect, pixel_ranks, publish, read_run


class ComparisonTests(unittest.TestCase):
    def test_blockwise_metrics_against_sklearn(self):
        rng = np.random.default_rng(42)
        y = np.arange(143) % 5 == 0
        for scores in (rng.integers(-3, 5, len(y)), np.ones(len(y)), rng.normal(size=len(y))):
            scores = scores.astype(np.float32)
            with tempfile.TemporaryFile() as background:
                for part in np.array_split(scores[~y], 4):
                    part.tofile(background)
                auc, ap = pixel_ranks(scores[y], background, block=9)
            self.assertAlmostEqual(auc, roc_auc_score(y, scores))
            self.assertAlmostEqual(ap, average_precision_score(y, scores))

    def test_rank_and_small_validation_set(self):
        for n, rank in [(42, 41), (12, 12), (78, 76), (59, 57)]:
            self.assertEqual(cutoff(list(range(n, 0, -1))), (rank, float(rank)))
        for invalid in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                cutoff(invalid)

    def test_fixed_cutoff_and_strict_alert(self):
        val = ["v1", "v2"]
        test = ["bottle/test/good/000.png", "bottle/test/crack/000.png"]
        for score in (3, 1000):
            scores = dict(zip(val + test, [1, 2, 2, score]))
            row, cases = detect("bottle", "Example", "Example", val, test, scores, {})
            self.assertEqual(row["threshold"], 2)
            self.assertEqual([r["alert"] for r in cases], [False, True])

    def test_vae_columns_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            header = "sample_id,split,anomaly_score,adjusted_score,map_path\n"
            key = "bottle/train/good/000.png"
            row = f"{key},validation,0.1,3.2,maps/bottle/train/good/000.npy\n"
            def read(rows):
                path.write_text(header + rows, encoding="utf-8")
                return read_run(path.parent, {"a": "anomaly_score", "b": "adjusted_score"},
                                {key: "validation"})
            _, scores = read(row)
            self.assertEqual(scores, {"a": {key: 0.1}, "b": {key: 3.2}})
            for bad in (row * 2, row.replace("validation", "test"), row.replace("3.2", "nan"),
                        row.replace("000.npy", "001.npy"), row.replace("000.png", "001.png"), row.replace("maps/", "../")):
                with self.assertRaises(ValueError):
                    read(bad)

    def test_existing_results_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            old = directory / "macro.csv"
            old.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                publish(directory, {}, {})
            self.assertEqual(old.read_bytes(), b"original")
