"""
Unit tests for reproduction/src/build_full_corpus_candidate_pool.py.

Covers:
  - Loading both full-corpus cosine and MMR CSVs and mapping all 100 Test Set 2 questions
  - Provenance preservation across cosine and MMR (method, rank, distance, chunk_id)
  - Exact per-question deduplication (never collapsing identical text across different questions)
  - Deterministic candidate IDs
  - Exact blinded template schema and zero forbidden column leakage
  - Pilot evaluation directory protection (refuses to write into retrieval_evaluation)
  - Refusal to overwrite completed annotations
  - Clear failure on missing or malformed input data
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from build_full_corpus_candidate_pool import (  # noqa: E402
    EXTRA_FORBIDDEN_BLINDED,
    build_full_corpus_pool,
)
from build_retrieval_candidate_pool import (  # noqa: E402
    TEMPLATE_COLUMNS,
    make_candidate_id,
)
from validate_retrieval_annotations import validate_annotations  # noqa: E402


class TestBuildFullCorpusCandidatePool(unittest.TestCase):
    def _make_fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        test_csv = root / "test_questions_100.csv"
        cosine_csv = root / "retrieval_cosine_test_set_2_top5.csv"
        mmr_csv = root / "retrieval_mmr_test_set_2_top5.csv"
        out_dir = root / "full_corpus_evaluation"

        pd.DataFrame(
            [
                {"title": "T1", "question": "Q1 bail?", "answer": "Ref A1", "type": "Anticipatory_bail"},
                {"title": "T2", "question": "Q2 cyber?", "answer": "Ref A2", "type": "Cyber_crime"},
            ]
        ).to_csv(test_csv, index=False)

        def row(qid, qtxt, method, rank, cid, fname, dtype, cidx, dist, passage):
            return {
                "question_id": qid,
                "question": qtxt,
                "dataset": "test_set_2",
                "retrieval_method": method,
                "rank": rank,
                "chunk_id": cid,
                "source_filename": fname,
                "document_type": dtype,
                "chunk_index": cidx,
                "distance": dist,
                "retrieved_passage": passage,
            }

        shared_text = "Section 438 CrPC governs anticipatory bail."
        # ts2_q_001 has shared_text in both cosine (rank 1) and mmr (rank 2);
        # ts2_q_002 ALSO has shared_text in cosine (rank 1) -> must NOT merge across questions!
        pd.DataFrame(
            [
                row("ts2_q_001", "Q1 bail?", "cosine", 1, "doc_1__chunk_00000", "doc_1.txt", "Indian Statute / Act", 0, 0.20, shared_text),
                row("ts2_q_001", "Q1 bail?", "cosine", 2, "doc_2__chunk_00000", "doc_2.txt", "Legal Article", 0, 0.25, "Unique cosine Q1."),
                row("ts2_q_002", "Q2 cyber?", "cosine", 1, "doc_1__chunk_00000", "doc_1.txt", "Indian Statute / Act", 0, 0.30, shared_text),
            ]
        ).to_csv(cosine_csv, index=False)

        pd.DataFrame(
            [
                row("ts2_q_001", "Q1 bail?", "mmr", 1, "doc_3__chunk_00000", "doc_3.txt", "Supreme Court Judgment", 0, 0.22, "Unique MMR Q1."),
                row("ts2_q_001", "Q1 bail?", "mmr", 2, "doc_1__chunk_00000", "doc_1.txt", "Indian Statute / Act", 0, 0.20, shared_text),
                row("ts2_q_002", "Q2 cyber?", "mmr", 1, "doc_4__chunk_00000", "doc_4.txt", "Indian Statute / Act", 0, 0.18, "Section 66 IT Act."),
            ]
        ).to_csv(mmr_csv, index=False)

        return cosine_csv, mmr_csv, test_csv, out_dir

    def test_01_dedup_provenance_blinding_and_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_csv, m_csv, t_csv, out_dir = self._make_fixture(Path(tmp))
            s1 = build_full_corpus_pool(c_csv, m_csv, t_csv, out_dir)
            s2 = build_full_corpus_pool(c_csv, m_csv, t_csv, out_dir)

            # 6 raw rows -> 1 cross-method exact duplicate within ts2_q_001 -> 5 unique candidates
            self.assertEqual(s1["total_raw_rows"], 6)
            self.assertEqual(s1["total_unique_candidates"], 5)
            self.assertEqual(s1["cross_method_overlap"], 1)
            self.assertEqual(s1["provenance_rows"], 6)
            self.assertEqual(s1["total_unique_candidates"], s2["total_unique_candidates"])

            # Distinct candidate IDs for identical text under different questions
            cid1 = make_candidate_id("ts2_q_001", "Section 438 CrPC governs anticipatory bail.")
            cid2 = make_candidate_id("ts2_q_002", "Section 438 CrPC governs anticipatory bail.")
            self.assertNotEqual(cid1, cid2)

            prov_df = pd.read_csv(out_dir / "candidate_provenance.csv")
            sub = prov_df[prov_df["candidate_id"] == cid1].sort_values("configuration")
            self.assertEqual(list(sub["configuration"]), ["cosine", "mmr"])
            self.assertEqual(list(sub["rank"]), [1, 2])

            tpl_df = pd.read_csv(out_dir / "human_annotation_template.csv", dtype=str, keep_default_na=False)
            self.assertEqual(list(tpl_df.columns), TEMPLATE_COLUMNS)
            self.assertFalse(set(tpl_df.columns) & EXTRA_FORBIDDEN_BLINDED)

            # Existing validator accepts the generated pool & template
            rep = validate_annotations(
                out_dir / "human_annotation_template.csv",
                out_dir / "retrieval_candidate_pool.csv",
                allow_incomplete=True,
            )
            self.assertTrue(rep.is_valid, f"Validator failed: {rep.errors}")

    def test_02_refuses_overwrite_completed_annotations_and_pilot_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_csv, m_csv, t_csv, out_dir = self._make_fixture(Path(tmp))
            build_full_corpus_pool(c_csv, m_csv, t_csv, out_dir)

            # Mark 1 row annotated
            tpl_path = out_dir / "human_annotation_template.csv"
            df = pd.read_csv(tpl_path, dtype=str, keep_default_na=False)
            df.loc[0, "relevance_score"] = "3"
            df.loc[0, "evidence_support"] = "supports"
            df.loc[0, "annotator_id"] = "ann_01"
            df.to_csv(tpl_path, index=False)

            with self.assertRaises(RuntimeError):
                build_full_corpus_pool(c_csv, m_csv, t_csv, out_dir)

            # Pilot directory guard
            pilot_like = Path(tmp) / "retrieval_evaluation"
            with self.assertRaises(ValueError):
                build_full_corpus_pool(c_csv, m_csv, t_csv, pilot_like)

    def test_03_malformed_and_missing_inputs_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_csv, m_csv, t_csv, out_dir = self._make_fixture(Path(tmp))
            # Missing file
            with self.assertRaises(FileNotFoundError):
                build_full_corpus_pool(Path(tmp) / "missing.csv", m_csv, t_csv, out_dir)

            # Question text mismatch
            bad_c = Path(tmp) / "bad_cosine.csv"
            df = pd.read_csv(c_csv)
            df.loc[0, "question"] = "Wrong question text?"
            df.to_csv(bad_c, index=False)
            with self.assertRaises(ValueError):
                build_full_corpus_pool(bad_c, m_csv, t_csv, out_dir)

    def test_04_real_full_corpus_100_questions_mapping(self) -> None:
        fc_dir = REPO_ROOT / "reproduction" / "results" / "full_corpus"
        c_csv = fc_dir / "retrieval_cosine_test_set_2_top5.csv"
        m_csv = fc_dir / "retrieval_mmr_test_set_2_top5.csv"
        t_csv = REPO_ROOT / "Test Set 2" / "test_questions_100.csv"
        if not (c_csv.is_file() and m_csv.is_file()):
            self.skipTest("Full-corpus retrieval CSVs not present.")

        with tempfile.TemporaryDirectory() as tmp:
            summary = build_full_corpus_pool(c_csv, m_csv, t_csv, Path(tmp) / "fc_eval")
            self.assertEqual(summary["num_questions"], 100)
            self.assertEqual(summary["raw_counts_by_method"], {"cosine": 500, "mmr": 500})
            self.assertEqual(summary["provenance_rows"], 1000)
            self.assertEqual(summary["total_unique_candidates"], 768)


if __name__ == "__main__":
    unittest.main()
