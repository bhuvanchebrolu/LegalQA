"""
Unit tests for the full 768-candidate independent human annotation workflow.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import (  # noqa: E402
    ANNOTATION_VALUE_COLUMNS,
    TEMPLATE_COLUMNS,
)
from prepare_full_annotation_workflow import (  # noqa: E402
    EXTRA_FORBIDDEN_COLUMNS,
    sha256_file,
)
from validate_retrieval_annotations import (  # noqa: E402
    VALID_EVIDENCE_LABELS,
    VALID_RELEVANCE_SCORES,
    validate_annotations,
)

EVAL_DIR = REPO_ROOT / "reproduction" / "results" / "full_corpus_evaluation"
FULL_DIR = EVAL_DIR / "full_annotation"
MASTER_PATH = EVAL_DIR / "human_annotation_template.csv"
POOL_PATH = EVAL_DIR / "retrieval_candidate_pool.csv"
PROV_PATH = EVAL_DIR / "candidate_provenance.csv"
ANN1_PATH = FULL_DIR / "annotator_1_full.csv"
ANN2_PATH = FULL_DIR / "annotator_2_full.csv"
GUIDELINES_PATH = FULL_DIR / "annotation_guidelines.md"
MANIFEST_PATH = FULL_DIR / "annotation_manifest.json"


class TestFullAnnotationWorkflow(unittest.TestCase):
    def test_01_both_annotator_files_identical_and_match_master(self) -> None:
        for p in (MASTER_PATH, POOL_PATH, PROV_PATH, ANN1_PATH, ANN2_PATH, GUIDELINES_PATH, MANIFEST_PATH):
            self.assertTrue(p.is_file(), f"Missing expected file: {p}")

        master = pd.read_csv(MASTER_PATH, dtype=str, keep_default_na=False)
        ann1 = pd.read_csv(ANN1_PATH, dtype=str, keep_default_na=False)
        ann2 = pd.read_csv(ANN2_PATH, dtype=str, keep_default_na=False)

        self.assertEqual(len(master), 768)
        self.assertEqual(len(ann1), 768)
        self.assertEqual(len(ann2), 768)

        # Both annotator files contain exactly the same candidates and source data
        pd.testing.assert_frame_equal(ann1, ann2)
        pd.testing.assert_frame_equal(ann1, master)

    def test_02_all_768_candidate_ids_unique_and_fields_blank(self) -> None:
        for path in (ANN1_PATH, ANN2_PATH):
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(df["candidate_id"].nunique(), 768)
            self.assertEqual(df["question_id"].nunique(), 100)
            for col in ANNOTATION_VALUE_COLUMNS:
                self.assertTrue(
                    df[col].str.strip().eq("").all(),
                    f"Non-blank annotation found in {path.name}:{col}",
                )

    def test_03_blinding_and_validator_compatibility(self) -> None:
        for path in (ANN1_PATH, ANN2_PATH):
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(list(df.columns), TEMPLATE_COLUMNS)
            self.assertEqual(set(df.columns) & EXTRA_FORBIDDEN_COLUMNS, set())

            rep = validate_annotations(path, POOL_PATH, allow_incomplete=True)
            self.assertTrue(rep.is_valid, f"Validation failed for {path.name}: {rep.errors}")
            self.assertEqual(rep.total_rows, 768)
            self.assertEqual(rep.completed_rows, 0)
            self.assertEqual(rep.incomplete_rows, 768)

    def test_04_manifest_hashes_and_guidelines_integrity(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["master_template_rows"], 768)
        self.assertEqual(manifest["counts"]["unique_candidate_ids"], 768)
        self.assertTrue(manifest["identity_checks"]["annotator_files_identical"])
        self.assertTrue(manifest["identity_checks"]["all_candidate_ids_unique"])
        self.assertTrue(manifest["identity_checks"]["all_annotation_fields_blank"])
        self.assertTrue(manifest["identity_checks"]["blinding_verified_no_leaked_columns"])

        hashes = manifest["file_hashes_sha256"]
        self.assertEqual(hashes["human_annotation_template.csv"], sha256_file(MASTER_PATH))
        self.assertEqual(hashes["retrieval_candidate_pool.csv"], sha256_file(POOL_PATH))
        self.assertEqual(hashes["candidate_provenance.csv"], sha256_file(PROV_PATH))
        self.assertEqual(hashes["annotator_1_full.csv"], sha256_file(ANN1_PATH))
        self.assertEqual(hashes["annotator_2_full.csv"], sha256_file(ANN2_PATH))
        self.assertEqual(hashes["annotation_guidelines.md"], sha256_file(GUIDELINES_PATH))

        guide_text = GUIDELINES_PATH.read_text(encoding="utf-8")
        for score in VALID_RELEVANCE_SCORES:
            self.assertIn(f"`{score}`", guide_text)
        for label in VALID_EVIDENCE_LABELS:
            self.assertIn(f"`{label}`", guide_text)


if __name__ == "__main__":
    unittest.main()
