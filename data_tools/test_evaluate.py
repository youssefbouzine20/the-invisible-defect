"""Known-answer checks for the shared evaluation protocol."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import (
    alert_metrics,
    bottle_threshold,
    evaluate_category,
    native_pixels,
    pooled_pixel_metrics,
)


class EvaluationTests(unittest.TestCase):
    def test_pooled_pixel_metrics_match_reference_with_ties(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            labels = rng.random(200) < 0.13
            scores = rng.integers(-10, 10, size=len(labels)).astype(np.float32)
            auc, ap = pooled_pixel_metrics(labels, scores)
            self.assertAlmostEqual(auc, roc_auc_score(labels, scores))
            self.assertAlmostEqual(ap, average_precision_score(labels, scores))

    def test_bottle_order_statistic_and_strict_tie(self):
        threshold = bottle_threshold(list(reversed(range(42))))
        self.assertEqual(threshold, 40.0)
        labels = np.array([True, False, True, False])
        scores = np.array([41.0, 41.0, 40.0, 40.0])
        alerts = alert_metrics(labels, scores, threshold)
        self.assertEqual([alerts[k] for k in (
            "true_positives", "false_positives", "false_negatives", "true_negatives",
        )], [1, 1, 1, 1])
        self.assertEqual(alerts["f1"], 0.5)

    def test_native_mask_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "bottle/test/broken_small/000.png"
            mask_path = root / "bottle/ground_truth/broken_small/000_mask.png"
            for path in (image_path, mask_path):
                path.parent.mkdir(parents=True)
            Image.new("RGB", (448, 224)).save(image_path)
            mask = np.zeros((224, 448), dtype=np.uint8)
            mask[20:30, 100:120] = 255
            Image.fromarray(mask).save(mask_path)
            heatmap = np.zeros((224, 224), dtype=np.float32)
            heatmap[20:30, 50:60] = 1
            truth, scores = native_pixels(root, image_path.relative_to(root).as_posix(), heatmap)
            self.assertEqual(truth.size, 224 * 448)
            np.testing.assert_array_equal(truth, mask.ravel() > 0)
            np.testing.assert_array_equal(scores.reshape(224, 448) > 0.5, mask > 0)

    def test_rejects_incomplete_category(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            evaluate_category(Path("data/raw/mvtec-ad"), "bottle", {})


if __name__ == "__main__":
    unittest.main()
