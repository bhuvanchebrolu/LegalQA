"""
Automated unit tests for `evaluate_qa_answers.py` covering all 12 required
dataset-join, exclusion, metric, and aggregation behaviors using small
synthetic fixtures.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from evaluate_qa_answers import (  # noqa: E402
    build_evaluation_dataset,
    compute_corpus_bleu,
    compute_lexical_scores,
    compute_semantic_cosine_similarities,
    configure_nltk_data,
    run_automated_qa_evaluation,
)
from nltk.translate.bleu_score import SmoothingFunction  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402


class _MockEncoder:
    def encode(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        out = []
        for t in texts:
            if "bail" in t.lower():
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return np.asarray(out, dtype=np.float32)


def _write_synthetic_inputs(tmp: Path, mismatch_q: bool = False, missing_ref: bool = False, dup_id: bool = False):
    gen_rows = [
        {"question_id": "ts2_q_001", "question": "What is anticipatory bail?", "answer": "Anticipatory bail is pre-arrest bail.", "retrieval_method": "mmr", "context_top_k": "2", "generation_status": "ok", "done_reason": "stop"},
        {"question_id": "ts2_q_002", "question": "What is cyber crime?", "answer": "Truncated answer", "retrieval_method": "mmr", "context_top_k": "2", "generation_status": "ok", "done_reason": "length"},
        {"question_id": "ts2_q_003", "question": "What is juvenile law?", "answer": "Juvenile Justice Act protects minors.", "retrieval_method": "mmr", "context_top_k": "2", "generation_status": "ok", "done_reason": "stop"},
    ]
    if dup_id:
        gen_rows[2]["question_id"] = "ts2_q_001"
    ref_rows = [
        {"question": "What is anticipatory bail?", "answer": "Anticipatory bail is pre-arrest bail.", "type": "Anticipatory_bail"},
        {"question": "WRONG QUESTION" if mismatch_q else "What is cyber crime?", "answer": "" if missing_ref else "Cyber crime involves computer offences.", "type": "Cyber_crime"},
        {"question": "What is juvenile law?", "answer": "Juvenile Justice Act protects children.", "type": "Juvenile"},
    ]
    prov_rows = [
        {"question_id": "ts2_q_001", "rank": "1", "chunk_id": "doc_1__chunk_00001", "source_filename": "doc_1.txt"},
        {"question_id": "ts2_q_001", "rank": "2", "chunk_id": "doc_2__chunk_00002", "source_filename": "doc_2.txt"},
        {"question_id": "ts2_q_002", "rank": "1", "chunk_id": "doc_3__chunk_00001", "source_filename": "doc_3.txt"},
        {"question_id": "ts2_q_002", "rank": "2", "chunk_id": "doc_4__chunk_00002", "source_filename": "doc_4.txt"},
        {"question_id": "ts2_q_003", "rank": "1", "chunk_id": "doc_5__chunk_00001", "source_filename": "doc_5.txt"},
        {"question_id": "ts2_q_003", "rank": "2", "chunk_id": "doc_6__chunk_00002", "source_filename": "doc_6.txt"},
    ]
    g_p, r_p, p_p = tmp / "gen.csv", tmp / "ref.csv", tmp / "prov.csv"
    pd.DataFrame(gen_rows).to_csv(g_p, index=False)
    pd.DataFrame(ref_rows).to_csv(r_p, index=False)
    pd.DataFrame(prov_rows).to_csv(p_p, index=False)
    return g_p, r_p, p_p


class TestEvaluateQAAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_nltk_data(REPO_ROOT / "reproduction" / "nltk_data")

    def test_01_to_05_join_validation_and_incomplete_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            g_p, r_p, p_p = _write_synthetic_inputs(tmp)
            df = build_evaluation_dataset(g_p, r_p, p_p, expected_rows=3)
            self.assertEqual(len(df), 3)
            self.assertEqual(df["eval_included"].tolist(), [True, False, True])

            # Question-text mismatch rejected
            g2, r2, p2 = _write_synthetic_inputs(tmp, mismatch_q=True)
            with self.assertRaises(ValueError):
                build_evaluation_dataset(g2, r2, p2, expected_rows=3)

            # Missing reference answer rejected
            g3, r3, p3 = _write_synthetic_inputs(tmp, missing_ref=True)
            with self.assertRaises(ValueError):
                build_evaluation_dataset(g3, r3, p3, expected_rows=3)

            # Duplicate question_id rejected
            g4, r4, p4 = _write_synthetic_inputs(tmp, dup_id=True)
            with self.assertRaises(ValueError):
                build_evaluation_dataset(g4, r4, p4, expected_rows=3)

    def test_06_to_10_metrics_rouge_bleu_meteor_semantic(self) -> None:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        smoother = SmoothingFunction().method1
        # Exact match yields 1.0 ROUGE and high METEOR/BLEU
        exact = compute_lexical_scores("Anticipatory bail is pre-arrest bail.", "Anticipatory bail is pre-arrest bail.", scorer, smoother)
        self.assertAlmostEqual(exact["rouge_1_f1"], 1.0)
        self.assertAlmostEqual(exact["rouge_2_f1"], 1.0)
        self.assertAlmostEqual(exact["rouge_l_f1"], 1.0)
        self.assertGreater(exact["meteor_corrected"], 0.9)
        self.assertGreater(exact["sentence_bleu_smoothed"], 0.9)

        cb = compute_corpus_bleu(["Anticipatory bail is pre-arrest bail."], ["Anticipatory bail is pre-arrest bail."], smoother)
        self.assertGreater(cb, 0.9)

        # Semantic cosine similarity
        sims = compute_semantic_cosine_similarities(
            ["Anticipatory bail", "Other topic"],
            ["Anticipatory bail", "Anticipatory bail"],
            encoder=_MockEncoder(),
        )
        self.assertAlmostEqual(float(sims[0]), 1.0)
        self.assertAlmostEqual(float(sims[1]), 0.0)

    def test_11_12_end_to_end_denominators_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            g_p, r_p, p_p = _write_synthetic_inputs(tmp)
            out_dir = tmp / "eval_out"
            res = run_automated_qa_evaluation(
                generated_csv=g_p,
                reference_csv=r_p,
                provenance_csv=p_p,
                output_dir=out_dir,
                nltk_data_dir=REPO_ROOT / "reproduction" / "nltk_data",
                model_cache_dir=REPO_ROOT / "reproduction" / "model_cache",
                expected_rows=3,
                encoder_override=_MockEncoder(),
            )
            self.assertEqual(res["overall_metrics"]["valid_n"], 2)
            self.assertEqual(res["overall_metrics"]["excluded_n"], 1)
            self.assertEqual(res["overall_metrics"]["excluded_question_ids"], ["ts2_q_002"])

            pq = pd.read_csv(out_dir / "per_question_metrics.csv")
            # Excluded row must have NaN metrics (never coerced to 0)
            excl_row = pq[pq["question_id"] == "ts2_q_002"].iloc[0]
            self.assertTrue(pd.isna(excl_row["rouge_1_f1"]))
            self.assertTrue(pd.isna(excl_row["mpnet_cosine_similarity"]))

            for fname in (
                "evaluation_dataset.csv",
                "per_question_metrics.csv",
                "overall_metrics.json",
                "category_metrics.csv",
                "evaluation_metadata.json",
                "evaluation_report.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()
