from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

from geoplan_mllm.data import ExistingGeoPlanDataset, prepared_report


class DataHygieneTests(unittest.TestCase):
    def test_placeholder_only_report_normalizes_to_empty(self) -> None:
        self.assertEqual(
            prepared_report(
                {"report": "___."}, "promptmrg_mimic_clean_report_v1", 100
            ),
            "",
        )

    def test_dataset_drops_empty_normalized_report_without_relabeling(self) -> None:
        rows = {
            "train": [
                {
                    "id": "empty-row",
                    "study_id": "empty-study",
                    "image_path": ["p10/empty.jpg"],
                    "report": "___",
                    "labels": [0] * 14,
                },
                {
                    "id": "valid-row",
                    "study_id": "valid-study",
                    "image_path": ["p10/valid.jpg"],
                    "report": "No focal airspace opacity.",
                    "labels": [0] * 14,
                },
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            annotation = Path(directory) / "annotations.json"
            annotation.write_text(json.dumps(rows), encoding="utf-8")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                dataset = ExistingGeoPlanDataset(
                    annotation_path=annotation,
                    image_root=directory,
                    split="train",
                    image_processor=None,
                    max_report_words=100,
                    report_normalization="promptmrg_mimic_clean_report_v1",
                    label_mapping="promptmrg_first14_explicit_v1",
                )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.dropped_empty_report_count, 1)
        self.assertEqual(dataset.dropped_empty_report_ids, ("empty-study",))
        self.assertTrue(any("Dropped 1 train samples" in str(item.message) for item in caught))


if __name__ == "__main__":
    unittest.main()
