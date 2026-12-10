from __future__ import annotations

import unittest

import numpy as np

from geoplan_mllm.evaluation.clinical_metrics import (
    compute_chexbert_metrics_from_states,
)


class ReportReliabilityMetricTests(unittest.TestCase):
    def test_report_nf_c_is_separate_and_uses_reference_abnormal_denominator(self) -> None:
        reference = np.zeros((3, 14), dtype=np.int64)
        prediction = np.zeros((3, 14), dtype=np.int64)

        reference[0, [0, 1]] = 1
        prediction[0, 0] = 1
        prediction[0, 13] = 1

        reference[1, 2] = 1
        prediction[1, [2, 3]] = 1

        reference[2, 13] = 1
        prediction[2, 13] = 1

        metrics = compute_chexbert_metrics_from_states(reference, prediction)
        self.assertAlmostEqual(metrics["report_omission"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["report_finding_precision"], 2.0 / 3.0)
        self.assertEqual(metrics["report_reference_abnormal_entries"], 2.0)
        self.assertEqual(metrics["report_nf_conflict_count"], 1.0)
        self.assertAlmostEqual(metrics["report_nf_c"], 0.5)

    def test_finding_precision_excludes_reference_normal_entries(self) -> None:
        reference = np.zeros((2, 14), dtype=np.int64)
        prediction = np.zeros_like(reference)
        reference[0, 0] = 1
        reference[1, 13] = 1
        prediction[:, 0] = 1

        metrics = compute_chexbert_metrics_from_states(reference, prediction)
        self.assertEqual(metrics["report_finding_precision"], 1.0)
        self.assertEqual(metrics["report_generated_positive_count"], 2.0)
        self.assertEqual(metrics["report_supported_generated_count"], 1.0)
        self.assertEqual(metrics["report_omission"], 0.0)
        self.assertEqual(metrics["report_nf_c"], 0.0)
        self.assertEqual(metrics["ce_micro_precision"], 0.5)

    def test_finding_precision_counts_false_positives_on_abnormal_entries(self) -> None:
        reference = np.zeros((1, 14), dtype=np.int64)
        prediction = np.zeros_like(reference)
        reference[0, 0] = 1
        prediction[0, [0, 1]] = 1

        metrics = compute_chexbert_metrics_from_states(reference, prediction)
        self.assertEqual(metrics["report_finding_precision"], 0.5)

    def test_finding_precision_is_zero_without_reference_abnormal_entries(self) -> None:
        reference = np.zeros((2, 14), dtype=np.int64)
        prediction = np.zeros_like(reference)
        reference[:, 13] = 1
        prediction[:, 0] = 1

        metrics = compute_chexbert_metrics_from_states(reference, prediction)
        self.assertEqual(metrics["report_finding_precision"], 0.0)
        self.assertEqual(metrics["report_generated_positive_count"], 2.0)
        self.assertEqual(metrics["report_reference_abnormal_entries"], 0.0)

    def test_finding_precision_is_zero_without_generated_positives(self) -> None:
        reference = np.zeros((1, 14), dtype=np.int64)
        prediction = np.zeros_like(reference)
        reference[0, 12] = 1

        metrics = compute_chexbert_metrics_from_states(reference, prediction)
        self.assertEqual(metrics["report_finding_precision"], 0.0)
        self.assertEqual(metrics["report_generated_positive_count"], 0.0)
        self.assertEqual(metrics["report_omission"], 1.0)


if __name__ == "__main__":
    unittest.main()
