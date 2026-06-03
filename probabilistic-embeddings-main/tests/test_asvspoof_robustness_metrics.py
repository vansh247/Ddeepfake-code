from unittest import TestCase, main

import numpy as np

from probabilistic_embeddings.commands.robustness import _classification_metrics


class TestAsvspoofRobustnessMetrics(TestCase):
    def test_probability_std_fields_present(self):
        y_true = np.asarray([0, 0, 1, 1], dtype=np.int64)
        y_pred = np.asarray([0, 0, 1, 1], dtype=np.int64)
        y_prob = np.asarray([0.10, 0.20, 0.70, 0.90], dtype=np.float32)

        metrics = _classification_metrics(y_true, y_pred, y_prob)

        self.assertAlmostEqual(metrics["spoof_probability_mean"], 0.475, places=6)
        self.assertAlmostEqual(metrics["spoof_probability_std"], float(np.std(y_prob)), places=6)
        self.assertAlmostEqual(metrics["bonafide_probability_mean"], 0.15, places=6)
        self.assertAlmostEqual(metrics["bonafide_probability_std"], float(np.std(y_prob[:2])), places=6)
        self.assertAlmostEqual(metrics["spoof_class_probability_mean"], 0.8, places=6)
        self.assertAlmostEqual(metrics["spoof_class_probability_std"], float(np.std(y_prob[2:])), places=6)

    def test_decision_threshold_overrides_default_predictions(self):
        y_true = np.asarray([0, 1, 1, 1], dtype=np.int64)
        y_pred = np.asarray([0, 1, 1, 1], dtype=np.int64)
        y_prob = np.asarray([0.20, 0.55, 0.58, 0.90], dtype=np.float32)

        metrics = _classification_metrics(y_true, y_pred, y_prob, decision_threshold=0.6)

        self.assertAlmostEqual(metrics["threshold_used"], 0.6, places=6)
        self.assertAlmostEqual(metrics["accuracy"], 0.5, places=6)
        self.assertAlmostEqual(metrics["precision"], 1.0, places=6)
        self.assertAlmostEqual(metrics["recall"], 1.0 / 3.0, places=6)


if __name__ == "__main__":
    main()
