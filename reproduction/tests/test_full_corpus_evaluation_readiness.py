"""
Synthetic fixture and edge-case readiness tests for the AILQA full-corpus
retrieval evaluation pipeline (`evaluate_human_retrieval.py` and
`validate_retrieval_annotations.py`).

Uses strictly synthetic temporary fixtures (no fabricated production judgments,
no modifications to production CSVs or pilot artifacts).
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import TEMPLATE_COLUMNS, make_candidate_id  # noqa: E402
from evaluate_human_retrieval import (  # noqa: E402
    aggregate_annotations,
    compute_inter_annotator_agreement,
    dcg_at_k,
    dcg_at_ranks,
    evaluate_retrieval,
    holm_adjust,
)
from validate_retrieval_annotations import validate_annotations  # noqa: E402


def _write_fixture(
    tmp_dir: Path,
    provenance_specs: List[Tuple[str, str, int, str]],
    annotation_specs: List[Tuple[str, str, str, str, str, str]],
) -> Tuple[Path, Path, Path]:
    """
    Build synthetic pool, provenance, and annotation CSVs in tmp_dir.

    provenance_specs: list of (question_id, config, rank, chunk_text)
    annotation_specs: list of (question_id, chunk_text, rel_score, evidence_support, annotator_id, notes)
    """
    prov_rows: List[Dict[str, object]] = []
    pool_map: Dict[Tuple[str, str], Dict[str, object]] = {}

    for idx, (qid, cfg, rank, text) in enumerate(provenance_specs):
        cid = make_candidate_id(qid, text)
        prov_rows.append(
            {
                "question_id": qid,
                "candidate_id": cid,
                "configuration": cfg,
                "rank": rank,
                "cosine_distance": round(0.1 + 0.01 * rank, 4),
                "cosine_similarity": round(0.9 - 0.01 * rank, 4),
                "chunk_id": f"doc_{idx}__chunk_00001",
                "document_id": f"doc_{idx}",
                "source_filename": f"doc_{idx}.txt",
                "document_type": "Supreme Court Judgment",
                "chunk_index": 1,
            }
        )
        if (qid, cid) not in pool_map:
            pool_map[(qid, cid)] = {
                "question_id": qid,
                "candidate_id": cid,
                "question": f"Synthetic question {qid}",
                "reference_answer": f"Synthetic answer {qid}",
                "source_filename": f"doc_{idx}.txt",
                "document_type": "Supreme Court Judgment",
                "chunk_text": text,
            }

    pool_df = pd.DataFrame(list(pool_map.values())).sort_values(
        ["question_id", "candidate_id"]
    )
    prov_df = pd.DataFrame(prov_rows)

    ann_rows: List[Dict[str, object]] = []
    for qid, text, rel, ev, ann_id, notes in annotation_specs:
        cid = make_candidate_id(qid, text)
        meta = pool_map.get(
            (qid, cid),
            {
                "question": f"Synthetic question {qid}",
                "reference_answer": f"Synthetic answer {qid}",
                "source_filename": "unknown.txt",
                "document_type": "Supreme Court Judgment",
                "chunk_text": text,
            },
        )
        ann_rows.append(
            {
                "question_id": qid,
                "candidate_id": cid,
                "question": meta["question"],
                "reference_answer": meta["reference_answer"],
                "source_filename": meta["source_filename"],
                "document_type": meta["document_type"],
                "chunk_text": text,
                "relevance_score": rel,
                "evidence_support": ev,
                "annotator_id": ann_id,
                "annotation_notes": notes,
            }
        )

    ann_df = pd.DataFrame(ann_rows, columns=TEMPLATE_COLUMNS)

    pool_path = tmp_dir / "retrieval_candidate_pool.csv"
    prov_path = tmp_dir / "candidate_provenance.csv"
    ann_path = tmp_dir / "annotations.csv"

    pool_df.to_csv(pool_path, index=False, encoding="utf-8")
    prov_df.to_csv(prov_path, index=False, encoding="utf-8")
    ann_df.to_csv(ann_path, index=False, encoding="utf-8")
    return pool_path, prov_path, ann_path


class TestFullCorpusEvaluationReadiness(unittest.TestCase):
    def test_01_exact_manual_metrics_and_edge_cases(self) -> None:
        """
        Verify exact hand-calculated Precision@5, Pooled Recall@5, MRR, nDCG@5,
        Hit Rate@5, and all 4 evidence rates across 4 edge-case questions:
          - q1: All relevant (cosine), mixed with contradictory evidence (mmr)
          - q2: No relevant results at all (pooled_rel_total == 0 -> Recall=NaN, nDCG=0 or DCG/IDCG)
          - q3: Duplicate candidate within cosine (4 unique < 5) + fewer than 5 unique
          - q4: Fewer than 5 candidates returned (3 unique for cosine, 3 for mmr)
        """
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # q1: 6 unique candidates in pool: c1(3,supports), c2(3,supports), c3(2,partially supports),
            #     c4(2,contradicts), c5(2,supports), c6(0,insufficient information)
            # Pooled relevant (>=2): 5 candidates -> rels sorted: [3, 3, 2, 2, 2, 0]
            # cosine gets [c1, c2, c3, c4, c5] (all 5 relevant)
            # mmr    gets [c6, c4, c1, c2, c3] (4 relevant, first relevant at rank 2, 1 contradicts)
            prov: List[Tuple[str, str, int, str]] = [
                ("q1", "cosine", 1, "q1_c1"),
                ("q1", "cosine", 2, "q1_c2"),
                ("q1", "cosine", 3, "q1_c3"),
                ("q1", "cosine", 4, "q1_c4"),
                ("q1", "cosine", 5, "q1_c5"),
                ("q1", "mmr", 1, "q1_c6"),
                ("q1", "mmr", 2, "q1_c4"),
                ("q1", "mmr", 3, "q1_c1"),
                ("q1", "mmr", 4, "q1_c2"),
                ("q1", "mmr", 5, "q1_c3"),
                # q2: No relevant results (all score 0 or 1)
                ("q2", "cosine", 1, "q2_c1"),
                ("q2", "cosine", 2, "q2_c2"),
                ("q2", "mmr", 1, "q2_c2"),
                ("q2", "mmr", 2, "q2_c1"),
                # q3: Within-cosine duplicate (rank 1 & 2 identical "q3_c1") -> 4 unique
                ("q3", "cosine", 1, "q3_c1"),
                ("q3", "cosine", 2, "q3_c1"),
                ("q3", "cosine", 3, "q3_c2"),
                ("q3", "cosine", 4, "q3_c3"),
                ("q3", "cosine", 5, "q3_c4"),
                ("q3", "mmr", 1, "q3_c2"),
                ("q3", "mmr", 2, "q3_c3"),
                ("q3", "mmr", 3, "q3_c4"),
            ]
            anns: List[Tuple[str, str, str, str, str, str]] = [
                ("q1", "q1_c1", "3", "supports", "ann_1", ""),
                ("q1", "q1_c2", "3", "supports", "ann_1", ""),
                ("q1", "q1_c3", "2", "partially supports", "ann_1", ""),
                ("q1", "q1_c4", "2", "contradicts", "ann_1", "contradicts ref"),
                ("q1", "q1_c5", "2", "supports", "ann_1", ""),
                ("q1", "q1_c6", "0", "insufficient information", "ann_1", ""),
                ("q2", "q2_c1", "0", "insufficient information", "ann_1", ""),
                ("q2", "q2_c2", "1", "insufficient information", "ann_1", ""),
                ("q3", "q3_c1", "0", "insufficient information", "ann_1", ""),
                ("q3", "q3_c2", "3", "supports", "ann_1", ""),
                ("q3", "q3_c3", "1", "insufficient information", "ann_1", ""),
                ("q3", "q3_c4", "2", "contradicts", "ann_1", ""),
            ]

            pool_p, prov_p, ann_p = _write_fixture(tmp, prov, anns)
            out_dir = tmp / "out"
            res = evaluate_retrieval(ann_p, pool_p, prov_p, out_dir)

            per_q = pd.read_csv(res["per_question_path"])
            summary = pd.read_csv(res["summary_path"])
            pairwise = pd.read_csv(res["pairwise_path"])

            # --- q1 cosine (all 5 relevant: [3,3,2,2,2]) ---
            r = per_q[(per_q["configuration"] == "cosine") & (per_q["question_id"] == "q1")].iloc[0]
            self.assertAlmostEqual(r["precision_at_5"], 1.0)
            self.assertAlmostEqual(r["pooled_recall_at_5"], 1.0)
            self.assertAlmostEqual(r["mrr"], 1.0)
            self.assertAlmostEqual(r["ndcg_at_5"], 1.0)
            self.assertAlmostEqual(r["hit_rate_at_5"], 1.0)
            self.assertAlmostEqual(r["strict_support_rate"], 3 / 5)
            self.assertAlmostEqual(r["inclusive_support_rate"], 4 / 5)
            self.assertAlmostEqual(r["contradiction_rate"], 1 / 5)
            self.assertAlmostEqual(r["insufficient_info_rate"], 0.0)

            # --- q1 mmr ([0,2,3,3,2]) ---
            r = per_q[(per_q["configuration"] == "mmr") & (per_q["question_id"] == "q1")].iloc[0]
            expected_idcg_q1 = dcg_at_k([3, 3, 2, 2, 2], k=5)
            expected_dcg_q1_mmr = dcg_at_k([0, 2, 3, 3, 2], k=5)
            self.assertAlmostEqual(r["precision_at_5"], 4 / 5)
            self.assertAlmostEqual(r["pooled_recall_at_5"], 4 / 5)
            self.assertAlmostEqual(r["mrr"], 0.5)  # first relevant at rank 2
            self.assertAlmostEqual(r["ndcg_at_5"], expected_dcg_q1_mmr / expected_idcg_q1)
            self.assertAlmostEqual(r["hit_rate_at_5"], 1.0)
            self.assertAlmostEqual(r["strict_support_rate"], 2 / 5)
            self.assertAlmostEqual(r["inclusive_support_rate"], 3 / 5)
            self.assertAlmostEqual(r["contradiction_rate"], 1 / 5)
            self.assertAlmostEqual(r["insufficient_info_rate"], 1 / 5)

            # --- q2 (no relevant results: rels [0,1] vs [1,0]) ---
            r_cos = per_q[(per_q["configuration"] == "cosine") & (per_q["question_id"] == "q2")].iloc[0]
            self.assertAlmostEqual(r_cos["precision_at_5"], 0.0)
            self.assertTrue(math.isnan(r_cos["pooled_recall_at_5"]))
            self.assertAlmostEqual(r_cos["mrr"], 0.0)
            self.assertAlmostEqual(r_cos["hit_rate_at_5"], 0.0)
            # Note: nDCG@5 uses graded relevance, so rel=1 still contributes non-zero DCG/IDCG
            expected_idcg_q2 = dcg_at_k([1, 0], k=5)
            self.assertAlmostEqual(r_cos["ndcg_at_5"], dcg_at_k([0, 1], k=5) / expected_idcg_q2)

            # --- q3 cosine (duplicate at ranks 1&2 collapsed -> 4 unique at original ranks [1, 3, 4, 5]) ---
            r_q3_cos = per_q[(per_q["configuration"] == "cosine") & (per_q["question_id"] == "q3")].iloc[0]
            self.assertEqual(int(r_q3_cos["unique_candidates_in_top_k"]), 4)
            self.assertAlmostEqual(r_q3_cos["precision_at_5"], 2 / 5)  # fixed denom k=5
            self.assertAlmostEqual(r_q3_cos["pooled_recall_at_5"], 2 / 2)
            # Original rank preserved: q3_c2 (rel=3) stays at rank 3 -> MRR = 1/3
            self.assertAlmostEqual(r_q3_cos["mrr"], 1.0 / 3.0)
            # Original ranks preserved in DCG: [0@1, 3@3, 1@4, 2@5]
            expected_idcg_q3 = dcg_at_k([3, 2, 1, 0], k=5)
            expected_dcg_q3_cos = dcg_at_ranks([0, 3, 1, 2], [1, 3, 4, 5], k=5)
            self.assertAlmostEqual(r_q3_cos["ndcg_at_5"], expected_dcg_q3_cos / expected_idcg_q3)
            # Evidence rates divide by n_unique=4 (duplicate counted only once)
            self.assertAlmostEqual(r_q3_cos["strict_support_rate"], 1 / 4)
            self.assertAlmostEqual(r_q3_cos["contradiction_rate"], 1 / 4)
            self.assertAlmostEqual(r_q3_cos["insufficient_info_rate"], 2 / 4)

            # --- q3 mmr (only 3 unique candidates: [3, 1, 2]) ---
            r_q3_mmr = per_q[(per_q["configuration"] == "mmr") & (per_q["question_id"] == "q3")].iloc[0]
            self.assertEqual(int(r_q3_mmr["unique_candidates_in_top_k"]), 3)
            self.assertAlmostEqual(r_q3_mmr["precision_at_5"], 2 / 5)
            self.assertAlmostEqual(r_q3_mmr["mrr"], 1.0)
            self.assertAlmostEqual(r_q3_mmr["strict_support_rate"], 1 / 3)
            self.assertAlmostEqual(r_q3_mmr["contradiction_rate"], 1 / 3)
            self.assertAlmostEqual(r_q3_mmr["insufficient_info_rate"], 1 / 3)

            # Verify summary and pairwise outputs exist and cover cosine vs mmr
            self.assertEqual(sorted(summary["configuration"].tolist()), ["cosine", "mmr"])
            self.assertEqual(len(pairwise), 9)  # 9 metrics * 1 pair (cosine vs mmr)
            # With 1 pair, holm p-value equals raw p-value
            for _, prow in pairwise.iterrows():
                self.assertAlmostEqual(prow["wilcoxon_p_holm"], prow["wilcoxon_p_raw"])
                self.assertAlmostEqual(prow["ttest_p_holm"], prow["ttest_p_raw"])

    def test_02_multiple_annotators_ties_and_iaa(self) -> None:
        """
        Verify multi-annotator aggregation (median relevance, majority/tie-broken
        evidence_support) and pairwise IAA computation for 2 and 3 annotators.
        """
        # 2 annotators with a tie:
        #   cand A: ann_1=(1, supports), ann_2=(2, contradicts)
        #     -> median relevance = 1.5 (float, < 2 threshold),
        #     -> evidence tie broken by priority: contradicts(2) < supports(3) => contradicts
        #   cand B: ann_1=(3, supports), ann_2=(1, insufficient information)
        #     -> median relevance = 2.0,
        #     -> evidence tie broken by priority: insufficient information(0) < supports(3) => insufficient information
        df2 = pd.DataFrame(
            [
                {"question_id": "q1", "candidate_id": "cA", "relevance_score": "1", "evidence_support": "supports", "annotator_id": "ann_1"},
                {"question_id": "q1", "candidate_id": "cA", "relevance_score": "2", "evidence_support": "contradicts", "annotator_id": "ann_2"},
                {"question_id": "q1", "candidate_id": "cB", "relevance_score": "3", "evidence_support": "supports", "annotator_id": "ann_1"},
                {"question_id": "q1", "candidate_id": "cB", "relevance_score": "1", "evidence_support": "insufficient information", "annotator_id": "ann_2"},
            ]
        )
        agg2 = aggregate_annotations(df2).set_index("candidate_id")
        self.assertAlmostEqual(agg2.loc["cA", "relevance_score"], 1.5)
        self.assertEqual(agg2.loc["cA", "evidence_support"], "contradicts")
        self.assertAlmostEqual(agg2.loc["cB", "relevance_score"], 2.0)
        self.assertEqual(agg2.loc["cB", "evidence_support"], "insufficient information")

        iaa2 = compute_inter_annotator_agreement(df2)
        self.assertEqual(iaa2["num_annotators"], 2)
        self.assertEqual(len(iaa2["pairs"]), 1)
        self.assertEqual(iaa2["pairs"][0]["shared_candidates"], 2)
        self.assertAlmostEqual(iaa2["pairs"][0]["evidence_percent_agreement"], 0.0)

        # 3 annotators: majority vote wins over priority
        df3 = pd.concat(
            [
                df2,
                pd.DataFrame(
                    [
                        {"question_id": "q1", "candidate_id": "cA", "relevance_score": "2", "evidence_support": "supports", "annotator_id": "ann_3"},
                        {"question_id": "q1", "candidate_id": "cB", "relevance_score": "3", "evidence_support": "supports", "annotator_id": "ann_3"},
                    ]
                ),
            ],
            ignore_index=True,
        )
        agg3 = aggregate_annotations(df3).set_index("candidate_id")
        self.assertAlmostEqual(agg3.loc["cA", "relevance_score"], 2.0)
        self.assertEqual(agg3.loc["cA", "evidence_support"], "supports")
        self.assertAlmostEqual(agg3.loc["cB", "relevance_score"], 3.0)
        self.assertEqual(agg3.loc["cB", "evidence_support"], "supports")

        iaa3 = compute_inter_annotator_agreement(df3)
        self.assertEqual(iaa3["num_annotators"], 3)
        self.assertEqual(len(iaa3["pairs"]), 3)  # (1,2), (1,3), (2,3)

    def test_03_missing_annotations_and_candidates_rejected(self) -> None:
        """
        Verify that missing annotations, missing candidates, or duplicate
        (question_id, candidate_id, annotator_id) rows are strictly rejected
        by validate_annotations and block evaluate_retrieval.
        """
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            prov = [
                ("q1", "cosine", 1, "t1"),
                ("q1", "mmr", 1, "t2"),
            ]
            # Incomplete annotation (blank relevance_score for t2)
            anns_incomplete = [
                ("q1", "t1", "3", "supports", "ann_1", ""),
                ("q1", "t2", "", "insufficient information", "ann_1", ""),
            ]
            pool_p, prov_p, ann_p = _write_fixture(tmp, prov, anns_incomplete)
            rep = validate_annotations(ann_p, pool_p, allow_incomplete=False)
            self.assertFalse(rep.is_valid)
            self.assertEqual(rep.incomplete_rows, 1)

            with self.assertRaises(RuntimeError):
                evaluate_retrieval(ann_p, pool_p, prov_p, tmp / "out")

            # Missing candidate t2 entirely
            anns_missing = [("q1", "t1", "3", "supports", "ann_1", "")]
            pool_p2, prov_p2, ann_p2 = _write_fixture(tmp, prov, anns_missing)
            rep2 = validate_annotations(ann_p2, pool_p2, allow_incomplete=False)
            self.assertFalse(rep2.is_valid)
            self.assertTrue(any("Missing 1 candidate pool pairs" in e for e in rep2.errors))

    def test_04_holm_adjust_step_down(self) -> None:
        adj = holm_adjust([0.01, 0.04, 0.03])
        # Sorted: 0.01 (*3 = 0.03), 0.03 (*2 = 0.06), 0.04 (*1 = 0.04 -> max 0.06)
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertAlmostEqual(adj[2], 0.06)

    def test_05_undefined_and_nondegenerate_kappa_json_safety(self) -> None:
        """
        Verify degenerate single-label kappa is serialized as JSON null (not NaN
        or 0.0) with an explanatory note, and non-degenerate kappa remains exact.
        """
        # Degenerate: both annotators give identical constant labels on all shared rows
        df_deg = pd.DataFrame(
            [
                {"question_id": "q1", "candidate_id": "c1", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a1"},
                {"question_id": "q1", "candidate_id": "c2", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a1"},
                {"question_id": "q1", "candidate_id": "c1", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a2"},
                {"question_id": "q1", "candidate_id": "c2", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a2"},
            ]
        )
        iaa_deg = compute_inter_annotator_agreement(df_deg)
        pair_deg = iaa_deg["pairs"][0]
        self.assertIsNone(pair_deg["relevance_weighted_cohen_kappa_quadratic"])
        self.assertIsNone(pair_deg["evidence_cohen_kappa_unweighted"])
        self.assertAlmostEqual(pair_deg["evidence_percent_agreement"], 1.0)
        self.assertIn("note", pair_deg)
        # Strict JSON serialization (allow_nan=False) must succeed with null
        serialized = json.dumps(iaa_deg, allow_nan=False)
        self.assertIn('"relevance_weighted_cohen_kappa_quadratic": null', serialized)
        self.assertIn('"evidence_cohen_kappa_unweighted": null', serialized)

        # Non-degenerate: perfect agreement across varied labels -> kappa = 1.0
        df_ok = pd.DataFrame(
            [
                {"question_id": "q1", "candidate_id": "c1", "relevance_score": "3", "evidence_support": "supports", "annotator_id": "a1"},
                {"question_id": "q1", "candidate_id": "c2", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a1"},
                {"question_id": "q1", "candidate_id": "c1", "relevance_score": "3", "evidence_support": "supports", "annotator_id": "a2"},
                {"question_id": "q1", "candidate_id": "c2", "relevance_score": "0", "evidence_support": "insufficient information", "annotator_id": "a2"},
            ]
        )
        iaa_ok = compute_inter_annotator_agreement(df_ok)
        pair_ok = iaa_ok["pairs"][0]
        self.assertAlmostEqual(pair_ok["relevance_weighted_cohen_kappa_quadratic"], 1.0)
        self.assertAlmostEqual(pair_ok["evidence_cohen_kappa_unweighted"], 1.0)
        self.assertAlmostEqual(pair_ok["evidence_percent_agreement"], 1.0)
        self.assertNotIn("note", pair_ok)


if __name__ == "__main__":
    unittest.main()
