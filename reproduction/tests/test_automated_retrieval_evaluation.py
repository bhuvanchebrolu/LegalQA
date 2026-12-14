"""
Unit tests for annotation-independent full-corpus retrieval evaluation
(`automated_retrieval_evaluation.py`).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from automated_retrieval_evaluation import (  # noqa: E402
    gini_coefficient,
    jaccard_similarity,
    mean_pairwise_cosine_similarity,
    mean_pairwise_jaccard,
    paired_bootstrap_ci,
    source_concentration_metrics,
    validate_retrieval_inputs,
)

AUTO_DIR = (
    REPO_ROOT
    / "reproduction"
    / "results"
    / "full_corpus_evaluation"
    / "automated_results"
)


class TestAutomatedRetrievalEvaluation(unittest.TestCase):
    def test_01_jaccard_and_pairwise_jaccard(self) -> None:
        self.assertAlmostEqual(jaccard_similarity({"a", "b"}, {"a", "b"}), 1.0)
        self.assertAlmostEqual(jaccard_similarity({"a", "b"}, {"c", "d"}), 0.0)
        self.assertAlmostEqual(jaccard_similarity({"a", "b"}, {"b", "c"}), 1.0 / 3.0)
        self.assertAlmostEqual(
            mean_pairwise_jaccard([{"a", "b"}, {"b", "c"}, {"a", "b"}]),
            (1.0 / 3.0 + 1.0 + 1.0 / 3.0) / 3.0,
        )

    def test_02_pairwise_cosine_similarity_and_ild(self) -> None:
        # Orthogonal unit vectors -> pairwise cosine similarity = 0.0
        ortho = np.eye(3, dtype=np.float32)
        self.assertAlmostEqual(mean_pairwise_cosine_similarity(ortho), 0.0)
        # Identical vectors -> pairwise cosine similarity = 1.0
        ident = np.ones((4, 3), dtype=np.float32)
        self.assertAlmostEqual(mean_pairwise_cosine_similarity(ident), 1.0)

    def test_03_gini_and_source_concentration(self) -> None:
        # Perfectly uniform counts -> Gini = 0.0
        self.assertAlmostEqual(gini_coefficient([2, 2, 2, 2]), 0.0)
        conc = source_concentration_metrics(pd.Series(["d1", "d1", "d2", "d3"]))
        self.assertEqual(conc["unique_source_documents"], 3)
        self.assertEqual(conc["max_retrievals_single_doc"], 2)
        self.assertAlmostEqual(conc["top_1_doc_share"], 0.5)
        self.assertAlmostEqual(conc["hhi"], 0.5**2 + 0.25**2 + 0.25**2)

    def test_04_bootstrap_ci_determinism(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        res1 = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
        res2 = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
        self.assertEqual(res1, res2)
        self.assertAlmostEqual(res1[0], 1.0)
        self.assertAlmostEqual(res1[1], 1.0)
        self.assertAlmostEqual(res1[2], 1.0)

    def test_05_validation_rejects_bad_schema(self) -> None:
        bad_df = pd.DataFrame({"question_id": ["q1"], "rank": [1]})
        rep = validate_retrieval_inputs(bad_df, bad_df, bad_df, bad_df, expected_questions=1, expected_top_k=1)
        self.assertFalse(rep["valid"])
        self.assertTrue(len(rep["errors"]) > 0)

    def test_06_generated_outputs_and_no_human_metrics(self) -> None:
        expected_files = [
            "automated_retrieval_metrics.csv",
            "per_question_comparison.csv",
            "retrieval_overlap.csv",
            "automated_evaluation_summary.json",
            "AUTOMATED_EVALUATION_REPORT.md",
        ]
        for fname in expected_files:
            self.assertTrue((AUTO_DIR / fname).is_file(), f"Missing output: {fname}")

        summary = json.loads((AUTO_DIR / "automated_evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["input_validation"]["valid"])
        self.assertTrue(summary["embedding_availability"]["available"])
        self.assertEqual(summary["embedding_availability"]["missing_embeddings"], 0)

        metrics_df = pd.read_csv(AUTO_DIR / "automated_retrieval_metrics.csv")
        self.assertEqual(sorted(metrics_df["retrieval_method"].tolist()), ["cosine", "mmr"])
        # Ensure no human-relevance metric columns exist
        forbidden_cols = {"precision_at_5", "pooled_recall_at_5", "mrr", "ndcg_at_5", "hit_rate_at_5"}
        self.assertEqual(set(metrics_df.columns) & forbidden_cols, set())

        per_q_df = pd.read_csv(AUTO_DIR / "per_question_comparison.csv")
        self.assertEqual(len(per_q_df), 100)


if __name__ == "__main__":
    unittest.main()
