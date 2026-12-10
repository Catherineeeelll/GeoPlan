from __future__ import annotations

import unittest

import numpy as np

from geoplan_mllm.ceiling_analysis import label_alignment_audit


class CeilingLabelAlignmentTests(unittest.TestCase):
    def test_small_annotation_chexbert_disagreement_is_audited(self) -> None:
        planner = np.zeros((512, 13), dtype=bool)
        reference = np.zeros((512, 14), dtype=np.int64)
        planner[:10, 2] = True
        reference[:8, 2] = 1
        audit = label_alignment_audit(planner, reference)
        self.assertTrue(audit["passed"])
        self.assertFalse(audit["sources_expected_identical"])
        self.assertEqual(audit["cell_mismatch_count"], 2)
        self.assertEqual(audit["row_mismatch_count"], 2)

    def test_gross_mapping_disagreement_fails_closed(self) -> None:
        planner = np.ones((20, 13), dtype=bool)
        reference = np.zeros((20, 14), dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "agreement is too low"):
            label_alignment_audit(planner, reference)


if __name__ == "__main__":
    unittest.main()
