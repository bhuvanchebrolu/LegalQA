"""
Focused automated tests for the Task 6 human-judged retrieval evaluation framework.

Covers:
  1. Exact-text deduplication (same question only; near-duplicates not merged)
  2. Provenance preservation across configurations and ranks
  3. Stable, deterministic candidate IDs
  4. Blinded annotation template generation (no config/rank/distance leakage)
  5. Annotation validation (strict mode, allow-incomplete mode, error detection)
  6. Safe reruns without overwriting completed annotations
  7. Refusal to compute final metrics on incomplete annotations
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import (  # noqa: E402
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
    build_candidate_pool,
    make_candidate_id,
)
from evaluate_human_retrieval import evaluate_retrieval  # noqa: E402
from validate_retrieval_annotations import validate_annotations  # noqa: E402


class TestRetrievalEvaluationFramework(unittest.TestCase):
    def _create_fixture(self, root: Path) -> tuple[Path, Path, Path]:
        pilot_dir = root / "pilot"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        out_dir = root / "out"
        test_csv = root / "test_questions.csv"

        pd.DataFrame(
            [
                {"title": "T1", "question": "Q1 text?", "answer": "Ref A1", "type": "Criminal"},
                {"title": "T2", "question": "Q2 text?", "answer": "Ref A2", "type": "Cyber_crime"},
            ]
        ).to_csv(test_csv, index=False)

        def row(qid, oidx, qtxt, qtype, rank, cid, did, fname, dtype, cidx, cs, ce, dist, text):
            return {
                "question_id": qid,
                "orig_row_idx": oidx,
                "question_type": qtype,
                "question": qtxt,
                "rank": rank,
                "chunk_id": cid,
                "document_id": did,
                "source_filename": fname,
                "document_type": dtype,
                "chunk_index": cidx,
                "chunk_start": cs,
                "chunk_end": ce,
                "cosine_distance": dist,
                "cosine_similarity": round(1.0 - dist, 6),
                "chunk_text": text,
            }

        # Exact duplicate text across original_a (rank 1) and original_b (rank 2) for q_01;
        # Near-duplicate (extra trailing period) in exp_d (rank 1) must NOT be merged.
        # Same text under q_02 must get a distinct candidate_id.
        exact_text = "Section 438 CrPC anticipatory bail rule."
        near_dup_text = "Section 438 CrPC anticipatory bail rule.."

        pd.DataFrame(
            [
                row("q_01", 0, "Q1 text?", "Criminal", 1, "doc_1__0", "doc_1", "doc_1.txt", "Indian Statute / Act", 0, 0, 40, 0.20, exact_text),
                row("q_02", 1, "Q2 text?", "Cyber_crime", 1, "doc_1__0", "doc_1", "doc_1.txt", "Indian Statute / Act", 0, 0, 40, 0.30, exact_text),
            ]
        ).to_csv(pilot_dir / "retrieval_cosine_ailqa_pilot_original_a.csv", index=False)

        pd.DataFrame(
            [
                row("q_01", 0, "Q1 text?", "Criminal", 1, "doc_2__0", "doc_2", "doc_2.txt", "Legal Article", 0, 0, 25, 0.15, "Other passage for Q1."),
                row("q_01", 0, "Q1 text?", "Criminal", 2, "doc_1__0", "doc_1", "doc_1.txt", "Indian Statute / Act", 0, 0, 40, 0.22, exact_text),
                row("q_02", 1, "Q2 text?", "Cyber_crime", 1, "doc_3__0", "doc_3", "doc_3.txt", "Supreme Court Judgment", 0, 0, 25, 0.25, "Cyber crime judgment."),
            ]
        ).to_csv(pilot_dir / "retrieval_cosine_ailqa_pilot_original_b.csv", index=False)

        pd.DataFrame(
            [
                row("q_01", 0, "Q1 text?", "Criminal", 1, "doc_1__1", "doc_1", "doc_1.txt", "Indian Statute / Act", 1, 0, 41, 0.18, near_dup_text),
                row("q_02", 1, "Q2 text?", "Cyber_crime", 1, "doc_4__0", "doc_4", "doc_4.txt", "Legal Article", 0, 0, 22, 0.21, "IT Act Section 66."),
            ]
        ).to_csv(pilot_dir / "retrieval_cosine_ailqa_pilot_exp_d.csv", index=False)

        return pilot_dir, test_csv, out_dir

    def test_exact_dedup_provenance_and_stable_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pilot_dir, test_csv, out_dir = self._create_fixture(Path(tmp))
            s1 = build_candidate_pool(pilot_dir, test_csv, out_dir)
            s2 = build_candidate_pool(pilot_dir, test_csv, out_dir)

            # 7 raw rows -> 1 exact duplicate collapsed within q_01 -> 6 unique candidates
            self.assertEqual(s1["total_raw_rows"], 7)
            self.assertEqual(s1["total_unique_candidates"], 6)
            self.assertEqual(s1["exact_duplicates_collapsed"], 1)
            self.assertEqual(s1["provenance_rows"], 7)

            pool_df = pd.read_csv(out_dir / "retrieval_candidate_pool.csv")
            prov_df = pd.read_csv(out_dir / "candidate_provenance.csv")

            # Candidate IDs are stable across reruns
            self.assertEqual(s1["total_unique_candidates"], s2["total_unique_candidates"])
            cid_q1 = make_candidate_id("q_01", "Section 438 CrPC anticipatory bail rule.")
            cid_q2 = make_candidate_id("q_02", "Section 438 CrPC anticipatory bail rule.")
            self.assertNotEqual(cid_q1, cid_q2)

            # Provenance preserves both original_a (rank 1, dist 0.20) and original_b (rank 2, dist 0.22)
            p_sub = prov_df[prov_df["candidate_id"] == cid_q1].sort_values("configuration")
            self.assertEqual(list(p_sub["configuration"]), ["original_a", "original_b"])
            self.assertEqual(list(p_sub["rank"]), [1, 2])
            self.assertEqual(list(p_sub["cosine_distance"]), [0.20, 0.22])

            # Near-duplicate was NOT merged
            self.assertEqual(len(pool_df[pool_df["question_id"] == "q_01"]), 3)

    def test_blinded_template_and_safe_rerun_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pilot_dir, test_csv, out_dir = self._create_fixture(Path(tmp))
            build_candidate_pool(pilot_dir, test_csv, out_dir)

            tpl_path = out_dir / "human_annotation_template.csv"
            tpl_df = pd.read_csv(tpl_path, dtype=str, keep_default_na=False)
            self.assertEqual(list(tpl_df.columns), TEMPLATE_COLUMNS)
            self.assertFalse(set(tpl_df.columns) & FORBIDDEN_BLINDED_COLUMNS)

            # Simulate human completing one row
            tpl_df.loc[0, "relevance_score"] = "3"
            tpl_df.loc[0, "evidence_support"] = "supports"
            tpl_df.loc[0, "annotator_id"] = "ann_01"
            tpl_df.to_csv(tpl_path, index=False)

            # Rerun must NOT overwrite completed annotations
            res = build_candidate_pool(pilot_dir, test_csv, out_dir)
            self.assertTrue(res["template_preserved"])
            reloaded = pd.read_csv(tpl_path, dtype=str, keep_default_na=False)
            self.assertEqual(reloaded.loc[0, "relevance_score"], "3")
            self.assertEqual(reloaded.loc[0, "evidence_support"], "supports")
            self.assertEqual(reloaded.loc[0, "annotator_id"], "ann_01")

    def test_validation_and_refusal_before_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pilot_dir, test_csv, out_dir = self._create_fixture(Path(tmp))
            build_candidate_pool(pilot_dir, test_csv, out_dir)
            pool_path = out_dir / "retrieval_candidate_pool.csv"
            prov_path = out_dir / "candidate_provenance.csv"
            tpl_path = out_dir / "human_annotation_template.csv"

            # Blank template passes --allow-incomplete, fails strict validation
            rep_inc = validate_annotations(tpl_path, pool_path, allow_incomplete=True)
            self.assertTrue(rep_inc.is_valid)
            self.assertEqual(rep_inc.completed_rows, 0)

            rep_strict = validate_annotations(tpl_path, pool_path, allow_incomplete=False)
            self.assertFalse(rep_strict.is_valid)

            # Evaluation script must refuse incomplete annotations
            with self.assertRaises(RuntimeError):
                evaluate_retrieval(tpl_path, pool_path, prov_path, out_dir / "metrics")

            # Invalid score/label caught
            bad_df = pd.read_csv(tpl_path, dtype=str, keep_default_na=False)
            bad_df["relevance_score"] = "5"
            bad_df["evidence_support"] = "maybe"
            bad_df["annotator_id"] = "ann_01"
            bad_path = out_dir / "bad.csv"
            bad_df.to_csv(bad_path, index=False)
            rep_bad = validate_annotations(bad_path, pool_path, allow_incomplete=False)
            self.assertFalse(rep_bad.is_valid)

            # Valid completed annotations pass strict validation
            good_df = pd.read_csv(tpl_path, dtype=str, keep_default_na=False)
            good_df["relevance_score"] = "2"
            good_df["evidence_support"] = "partially supports"
            good_df["annotator_id"] = "ann_01"
            good_path = out_dir / "good.csv"
            good_df.to_csv(good_path, index=False)
            rep_good = validate_annotations(good_path, pool_path, allow_incomplete=False)
            self.assertTrue(rep_good.is_valid)
            self.assertEqual(rep_good.completed_rows, 6)


if __name__ == "__main__":
    unittest.main()
