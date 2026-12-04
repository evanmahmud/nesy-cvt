import json
import math
import unittest

from nesy_cvt import NesyCVTConfig
from nesy_cvt.metrics import (
    accuracy_at_k,
    expected_calibration_error,
    macro_f1,
    multiclass_ovr_macro_auc,
)


class ConfigAndMetricsTests(unittest.TestCase):
    def test_config_round_trips_through_json(self):
        config = NesyCVTConfig(
            image_size=32,
            num_classes=100,
            embed_dim=64,
            depths=(1, 2),
            num_heads=4,
            concept_dim=16,
        )

        restored = NesyCVTConfig.from_json(config.to_json())

        self.assertEqual(restored.image_size, 32)
        self.assertEqual(restored.num_classes, 100)
        self.assertEqual(restored.embed_dim, 64)
        self.assertEqual(restored.depths, (1, 2))
        self.assertEqual(restored.num_heads, 4)
        self.assertEqual(json.loads(restored.to_json())["model_type"], "nesy-cvt")

    def test_accuracy_top_k_counts_correct_predictions(self):
        logits = [
            [0.1, 0.8, 0.2],
            [0.7, 0.1, 0.2],
            [0.2, 0.3, 0.5],
        ]
        labels = [1, 2, 0]

        scores = accuracy_at_k(logits, labels, topk=(1, 2))

        self.assertAlmostEqual(scores["top1"], 1 / 3)
        self.assertAlmostEqual(scores["top2"], 2 / 3)

    def test_macro_f1_averages_per_class_f1(self):
        predictions = [0, 1, 1, 2]
        labels = [0, 1, 2, 2]

        score = macro_f1(predictions, labels, num_classes=3)

        self.assertAlmostEqual(score, (1.0 + (2 / 3) + (2 / 3)) / 3)

    def test_expected_calibration_error_uses_confidence_bins(self):
        confidences = [0.95, 0.8, 0.4, 0.2]
        correct = [True, True, False, True]

        score = expected_calibration_error(confidences, correct, num_bins=2)

        self.assertTrue(math.isfinite(score))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_multiclass_auc_skips_classes_missing_from_labels(self):
        score = multiclass_ovr_macro_auc(
            [[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]],
            [0, 1],
            num_classes=3,
        )

        self.assertEqual(score, 1.0)

    def test_multiclass_auc_returns_none_when_no_class_auc_is_defined(self):
        score = multiclass_ovr_macro_auc(
            [[0.8, 0.2], [0.6, 0.4]],
            [0, 0],
            num_classes=2,
        )

        self.assertIsNone(score)

    def test_multiclass_auc_rejects_invalid_inputs(self):
        invalid_cases = (
            ([[0.8, 0.2]], [2], 2),
            ([[float("nan"), 0.0]], [0], 2),
            ([[-0.1, 1.1]], [0], 2),
            ([[0.8, 0.2]], [0], 1),
        )
        for probabilities, labels, num_classes in invalid_cases:
            with (
                self.subTest(probabilities=probabilities, labels=labels, num_classes=num_classes),
                self.assertRaises(ValueError),
            ):
                multiclass_ovr_macro_auc(probabilities, labels, num_classes)

    def test_config_rejects_invalid_ranges_and_model_dimensions(self):
        invalid_configs = (
            {"in_channels": 0},
            {"mlp_ratio": 0.001},
            {"dropout": -0.1},
            {"dropout": 1.0},
            {"dropout": float("nan")},
            {"layer_norm_eps": float("inf")},
            {"rule_loss_weight": -0.1},
            {"concept_loss_weight": float("nan")},
            {"prototype_loss_weight": -1.0},
            {"spectral_loss_weight": float("inf")},
        )
        for overrides in invalid_configs:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                NesyCVTConfig(**overrides)


if __name__ == "__main__":
    unittest.main()
