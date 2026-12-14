"""
Independent read-only audit script for the completed AILQA 2x2 Comparative RAG
Experiments (Audits A-G).

Writes ONLY under `reproduction/comparative_experiments/audit/`:
  - INDEPENDENT_METRIC_CHECKS.csv
  - FAILURE_ANALYSIS.csv
  - INTEGRITY_VERIFICATION.json

Never modifies any existing answers, provenance, errors, evaluations,
checkpoints, baseline files, or ChromaDB collections.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    PINNED_MODEL_REVISION,
    connect_full_corpus_collection,
)

AUDIT_DIR = Path(__file__).resolve().parent
COMP_DIR = REPO_ROOT / "reproduction" / "results" / "qa_pipeline" / "comparative"
EVAL_DIR = COMP_DIR / "evaluation"
EXP_OUT_DIR = REPO_ROOT / "reproduction" / "comparative_experiments"

CONFIGS = [
    ("E1", "cosine_top2", "cosine", 2, 100),
    ("E2", "cosine_top5", "cosine", 5, 100),
    ("E3", "mmr_top2", "mmr", 2, 98),
    ("E4", "mmr_top5", "mmr", 5, 96),
]

APPROVED_DIGEST = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"
APPROVED_PROMPT_HASH = "de1c927ea4772d7c2e7856894bd47d0e0cef0711768627382ed8772d4da3698e"
METRIC_COLS = [
    "rouge_1_f1",
    "rouge_2_f1",
    "rouge_l_f1",
    "sentence_bleu_smoothed",
    "meteor_corrected",
    "mpnet_cosine_similarity",
]


def main() -> None:
    ts2 = pd.read_csv(REPO_ROOT / "Test Set 2" / "test_questions_100.csv")
    ts2["question_id"] = [f"ts2_q_{i + 1:03d}" for i in range(len(ts2))]
    expected_qids = ts2["question_id"].tolist()
    qid_to_cat = dict(zip(ts2["question_id"], ts2["type"]))

    comp_res_df = pd.read_csv(EXP_OUT_DIR / "COMPARATIVE_RESULTS.csv").set_index("config")
    cat_comp_df = pd.read_csv(EXP_OUT_DIR / "CATEGORY_COMPARISON.csv")
    stats_df = pd.read_csv(EXP_OUT_DIR / "PAIRED_STATISTICAL_TESTS.csv")

    metric_check_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []
    config_identities: Dict[str, Any] = {}
    provenance_summary: Dict[str, Any] = {}

    fingerprints: Dict[str, str] = {}

    for eid, cname, exp_method, exp_k, exp_valid in CONFIGS:
        g_dir = COMP_DIR / cname
        e_dir = EVAL_DIR / cname

        ans = pd.read_csv(g_dir / f"{cname}.csv")
        prov = pd.read_csv(g_dir / f"{cname}_provenance.csv")
        err = pd.read_csv(g_dir / f"{cname}_errors.csv")
        g_meta = json.loads((g_dir / f"{cname}_metadata.json").read_text(encoding="utf-8"))
        exp_cfg = json.loads((g_dir / "checkpoints" / "_experiment_config.json").read_text(encoding="utf-8"))
        ckpts = list((g_dir / "checkpoints").glob("ts2_q_*.json"))

        pq = pd.read_csv(e_dir / "per_question_metrics.csv")
        ds = pd.read_csv(e_dir / "evaluation_dataset.csv")
        ov = json.loads((e_dir / "overall_metrics.json").read_text(encoding="utf-8"))

        # Audit A: completeness & dataset consistency
        assert len(ans) == 100 and ans["question_id"].nunique() == 100
        assert ans["question_id"].tolist() == expected_qids
        valid_pq = pq[pq["eval_included"] == True]
        excl_pq = pq[pq["eval_included"] == False]
        assert len(valid_pq) == exp_valid, f"{cname}: expected {exp_valid}, got {len(valid_pq)}"
        assert len(ckpts) == exp_valid, f"{cname}: ckpts {len(ckpts)} != {exp_valid}"
        assert len(err) == 100 - exp_valid
        # Excluded rows must have NaN metrics (never 0)
        for _, erow in excl_pq.iterrows():
            for mc in METRIC_COLS:
                assert pd.isna(erow[mc]), f"{cname} {erow['question_id']} {mc} is not NaN"

        # Audit B: provenance integrity
        prov_counts = prov.groupby("question_id").size()
        dup_chunks_within_q = int(prov.duplicated(subset=["question_id", "chunk_id"]).sum())
        provenance_summary[cname] = {
            "total_provenance_rows": int(len(prov)),
            "expected_rows": 100 * exp_k,
            "min_per_q": int(prov_counts.min()),
            "max_per_q": int(prov_counts.max()),
            "missing_chunk_ids": int(prov["chunk_id"].isna().sum()),
            "missing_source_filenames": int(prov["source_filename"].isna().sum()),
            "duplicate_chunk_ids_within_q": dup_chunks_within_q,
            "method_matches": bool((prov["retrieval_method"] == exp_method).all()),
            "top_k_matches": bool((prov["top_k"] == exp_k).all()),
        }

        # Audit C: independent numerical recalculation
        for mc in METRIC_COLS:
            recalc_mean = float(valid_pq[mc].mean())
            recalc_std = float(valid_pq[mc].std())
            rep_mean = float(comp_res_df.loc[cname, f"{mc}_mean"])
            rep_std = float(comp_res_df.loc[cname, f"{mc}_std"])
            metric_check_rows.append(
                {
                    "config": cname,
                    "metric": mc,
                    "valid_n": int(len(valid_pq)),
                    "recalc_mean": round(recalc_mean, 6),
                    "reported_mean": round(rep_mean, 6),
                    "abs_diff_mean": round(abs(recalc_mean - rep_mean), 8),
                    "recalc_std": round(recalc_std, 6),
                    "reported_std": round(rep_std, 6),
                    "abs_diff_std": round(abs(recalc_std - rep_std), 8),
                    "match": abs(recalc_mean - rep_mean) < 1e-5 and abs(recalc_std - rep_std) < 1e-5,
                }
            )

        # Answer length check
        valid_ds = ds[ds["eval_included"] == True]
        recalc_words = float(valid_ds["generated_answer"].astype(str).apply(lambda s: len(s.split())).mean())
        rep_words = float(comp_res_df.loc[cname, "mean_answer_words"])
        metric_check_rows.append(
            {
                "config": cname,
                "metric": "mean_answer_words",
                "valid_n": int(len(valid_ds)),
                "recalc_mean": round(recalc_words, 2),
                "reported_mean": round(rep_words, 2),
                "abs_diff_mean": round(abs(recalc_words - rep_words), 4),
                "recalc_std": None,
                "reported_std": None,
                "abs_diff_std": None,
                "match": abs(recalc_words - rep_words) <= 0.1,
            }
        )

        # Audit E: failure analysis
        for _, frow in err.iterrows():
            qid = str(frow["question_id"])
            done_r = str(frow["done_reason"]) if not pd.isna(frow["done_reason"]) else ""
            err_m = str(frow["error_message"]) if not pd.isna(frow["error_message"]) else ""
            if done_r == "length":
                ftype = "truncated_max_tokens"
            elif "timed out" in err_m.lower():
                ftype = "timeout"
            elif not str(frow["answer"]).strip():
                ftype = "empty_answer"
            else:
                ftype = "other_error"
            failure_rows.append(
                {
                    "config": cname,
                    "question_id": qid,
                    "category": qid_to_cat.get(qid, ""),
                    "failure_type": ftype,
                    "generation_status": str(frow["generation_status"]),
                    "done_reason": done_r,
                    "prompt_eval_count": None if pd.isna(frow["prompt_eval_count"]) else int(frow["prompt_eval_count"]),
                    "eval_count": None if pd.isna(frow["eval_count"]) else int(frow["eval_count"]),
                    "generation_time_seconds": float(frow["generation_time_seconds"]),
                    "error_message": err_m,
                }
            )

        # Audit F: identity checks
        c_dict = exp_cfg["config"]
        fingerprints[cname] = exp_cfg["config_fingerprint"]
        config_identities[cname] = {
            "fingerprint": exp_cfg["config_fingerprint"],
            "model_digest_matches": c_dict["model_digest"] == APPROVED_DIGEST,
            "prompt_name": c_dict["prompt_name"],
            "prompt_version": c_dict["prompt_version"],
            "prompt_hash_matches": c_dict["prompt_content_hash"] == APPROVED_PROMPT_HASH,
            "temperature": c_dict["temperature"],
            "max_output_tokens": c_dict["max_output_tokens"],
            "retrieval_method": c_dict["retrieval_method"],
            "context_top_k": c_dict["context_top_k"],
            "embedding_revision_matches": c_dict["embedding_model_revision"] == PINNED_MODEL_REVISION,
        }

    # Audit D: statistical summary check
    stats_check = {
        "total_tests": int(len(stats_df)),
        "unique_metrics": int(stats_df["metric"].nunique()),
        "all_p_holm_ge_0_05": bool((stats_df["wilcoxon_p_holm"] >= 0.05).all()),
        "min_p_holm": float(stats_df["wilcoxon_p_holm"].min()),
        "corpus_bleu_rows": int((stats_df["metric"] == "corpus_bleu_smoothed").sum()),
        "corpus_bleu_no_wilcoxon_stat": bool(
            stats_df[stats_df["metric"] == "corpus_bleu_smoothed"]["wilcoxon_stat"].isna().all()
        ),
    }

    # Audit G: baseline & corpus integrity
    snapshot = json.loads((EXP_OUT_DIR / "baseline_integrity_hashes.json").read_text(encoding="utf-8"))
    baseline_checks: Dict[str, bool] = {}
    for rel_path, expected_hash in snapshot["baseline_sha256"].items():
        actual = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        baseline_checks[rel_path] = actual == expected_hash

    db_dir = REPO_ROOT / "reproduction" / "vector_db" / "full_corpus" / DEFAULT_COLLECTION_NAME
    _, col = connect_full_corpus_collection(db_dir, DEFAULT_COLLECTION_NAME)
    chroma_count = int(col.count())
    chroma_meta_matches = dict(col.metadata or {}) == dict(snapshot["chroma_metadata"] or {})

    integrity_payload = {
        "all_baseline_hashes_match": all(baseline_checks.values()),
        "verified_baseline_files": len(baseline_checks),
        "baseline_file_checks": baseline_checks,
        "chroma_count": chroma_count,
        "chroma_count_matches_130085": chroma_count == 130085,
        "chroma_metadata_matches": chroma_meta_matches,
        "all_4_fingerprints_distinct": len(set(fingerprints.values())) == 4,
        "config_identities": config_identities,
        "provenance_summary": provenance_summary,
        "stats_check": stats_check,
    }

    pd.DataFrame(metric_check_rows).to_csv(AUDIT_DIR / "INDEPENDENT_METRIC_CHECKS.csv", index=False, encoding="utf-8")
    pd.DataFrame(failure_rows).to_csv(AUDIT_DIR / "FAILURE_ANALYSIS.csv", index=False, encoding="utf-8")
    (AUDIT_DIR / "INTEGRITY_VERIFICATION.json").write_text(
        json.dumps(integrity_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    print("AUDIT_COMPLETE")
    print("all_metric_checks_match:", all(r["match"] for r in metric_check_rows), "count:", len(metric_check_rows))
    print("all_baseline_hashes_match:", integrity_payload["all_baseline_hashes_match"])
    print("chroma_count:", chroma_count, "meta_match:", chroma_meta_matches)
    print("stats_check:", stats_check)
    print("FAILURES:", failure_rows)


if __name__ == "__main__":
    main()
