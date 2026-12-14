"""
Unit tests for the full-corpus human-annotation calibration batch
(ts2_q_001 through ts2_q_005).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import (  # noqa: E402
    ANNOTATION_VALUE_COLUMNS,
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
)
from prepare_calibration_batch import DEFAULT_CALIBRATION_QUESTIONS  # noqa: E402
from validate_retrieval_annotations import (  # noqa: E402
    VALID_EVIDENCE_LABELS,
    VALID_RELEVANCE_SCORES,
)

EVAL_DIR = REPO_ROOT / "reproduction" / "results" / "full_corpus_evaluation"
CAL_DIR = EVAL_DIR / "calibration"
MASTER_PATH = EVAL_DIR / "human_annotation_template.csv"
ANN1_PATH = CAL_DIR / "annotator_1_calibration.csv"
ANN2_PATH = CAL_DIR / "annotator_2_calibration.csv"
GUIDELINES_PATH = CAL_DIR / "calibration_guidelines.md"


class TestCalibrationBatch(unittest.TestCase):
    def test_01_files_exist_and_match_master_subset(self) -> None:
        self.assertTrue(MASTER_PATH.is_file())
        self.assertTrue(ANN1_PATH.is_file())
        self.assertTrue(ANN2_PATH.is_file())
        self.assertTrue(GUIDELINES_PATH.is_file())

        master = pd.read_csv(MASTER_PATH, dtype=str, keep_default_na=False)
        ann1 = pd.read_csv(ANN1_PATH, dtype=str, keep_default_na=False)
        ann2 = pd.read_csv(ANN2_PATH, dtype=str, keep_default_na=False)

        # Master template untouched (768 rows, all annotation columns blank)
        self.assertEqual(len(master), 768)
        for col in ANNOTATION_VALUE_COLUMNS:
            self.assertTrue(master[col].str.strip().eq("").all())

        # Both calibration CSVs are identical
        pd.testing.assert_frame_equal(ann1, ann2)

        # Exact question subset ts2_q_001 .. ts2_q_005
        expected = (
            master[master["question_id"].isin(DEFAULT_CALIBRATION_QUESTIONS)]
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(ann1, expected)
        self.assertEqual(
            sorted(ann1["question_id"].unique().tolist()),
            DEFAULT_CALIBRATION_QUESTIONS,
        )

    def test_02_schema_blinding_and_blank_annotations(self) -> None:
        for path in (ANN1_PATH, ANN2_PATH):
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(list(df.columns), TEMPLATE_COLUMNS)
            self.assertEqual(set(df.columns) & FORBIDDEN_BLINDED_COLUMNS, set())
            for col in ANNOTATION_VALUE_COLUMNS:
                self.assertTrue(
                    df[col].str.strip().eq("").all(),
                    f"Non-blank values found in {path.name}:{col}",
                )

    def test_03_guidelines_contain_exact_validator_labels(self) -> None:
        text = GUIDELINES_PATH.read_text(encoding="utf-8")
        for score in VALID_RELEVANCE_SCORES:
            self.assertIn(f"`{score}`", text)
        for label in VALID_EVIDENCE_LABELS:
            self.assertIn(f"`{label}`", text)


if __name__ == "__main__":
    unittest.main()
