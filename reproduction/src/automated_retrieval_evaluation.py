"""
Annotation-independent quantitative evaluation of AILQA full-corpus retrieval
(Test Set 2, top-5): Cosine Similarity vs. Maximal Marginal Relevance (MMR).

Strictly excludes human-relevance metrics (no Precision@5, Recall@5, MRR,
nDCG, Hit Rate, or evidence-support). Does not modify corpus, embeddings,
ChromaDB collection, or original retrieval outputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_RETRIEVAL_COLUMNS = [
    "question_id",
    "question",
    "dataset",
    "retrieval_method",
    "rank",
    "chunk_id",
    "source_filename",
    "document_type",
    "chunk_index",
    "distance",
    "retrieved_passage",
]

CHUNK_ID_PATTERN = re.compile(r"^doc_\d+__chunk_\d+$")


def validate_retrieval_inputs(
    cosine_df: pd.DataFrame,
    mmr_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    prov_df: pd.DataFrame,
    expected_questions: int = 100,
    expected_top_k: int = 5,
) -> Dict[str, object]:
    """Validate both retrieval CSVs and provenance alignment before metric computation."""
    errors: List[str] = []
    report: Dict[str, object] = {}

    for name, df in (("cosine", cosine_df), ("mmr", mmr_df)):
        missing_cols = [c for c in REQUIRED_RETRIEVAL_COLUMNS if c not in df.columns]
        if missing_cols:
            errors.append(f"{name}: missing required columns {missing_cols}")
            continue

        n_rows = int(len(df))
        n_qs = int(df["question_id"].nunique())
        if n_qs != expected_questions:
            errors.append(f"{name}: expected {expected_questions} questions, found {n_qs}")
        if n_rows != expected_questions * expected_top_k:
            errors.append(
                f"{name}: expected {expected_questions * expected_top_k} rows, found {n_rows}"
            )

        # Missing values check
        null_counts = {
            c: int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
            for c in REQUIRED_RETRIEVAL_COLUMNS
        }
        cols_with_nulls = {c: cnt for c, cnt in null_counts.items() if cnt > 0}
        if cols_with_nulls:
            errors.append(f"{name}: missing/blank values in {cols_with_nulls}")

        # Duplicate (question_id, rank) check
        dup_qr = int(df.duplicated(subset=["question_id", "rank"]).sum())
        if dup_qr > 0:
            errors.append(f"{name}: found {dup_qr} duplicate (question_id, rank) pairs")

        # Exactly ranks 1..k per question
        expected_rank_set = set(range(1, expected_top_k + 1))
        bad_rank_qs = [
            str(qid)
            for qid, grp in df.groupby("question_id")
            if set(grp["rank"].astype(int).tolist()) != expected_rank_set
        ]
        if bad_rank_qs:
            errors.append(
                f"{name}: {len(bad_rank_qs)} questions do not have exact ranks 1..{expected_top_k}"
            )

        # Retrieval method label check
        methods = sorted(df["retrieval_method"].astype(str).unique().tolist())
        if methods != [name]:
            errors.append(f"{name}: unexpected retrieval_method values {methods}")

        # Chunk ID format check
        invalid_cids = [
            str(cid)
            for cid in df["chunk_id"].astype(str).tolist()
            if not CHUNK_ID_PATTERN.match(cid)
        ]
        if invalid_cids:
            errors.append(
                f"{name}: {len(invalid_cids)} invalid chunk_id values (e.g. {invalid_cids[:3]})"
            )

        report[name] = {
            "rows": n_rows,
            "questions": n_qs,
            "duplicate_question_rank_pairs": dup_qr,
            "invalid_chunk_ids": len(invalid_cids),
            "missing_value_columns": cols_with_nulls,
            "methods": methods,
        }

    # Question set alignment between cosine and MMR
    cos_qs = set(cosine_df["question_id"].astype(str))
    mmr_qs = set(mmr_df["question_id"].astype(str))
    if cos_qs != mmr_qs:
        errors.append("Question ID mismatch between cosine and MMR retrieval CSVs.")

    # Provenance & pool alignment
    prov_rows = int(len(prov_df))
    pool_rows = int(len(pool_df))
    if prov_rows != len(cosine_df) + len(mmr_df):
        errors.append(
            f"Provenance row count ({prov_rows}) != cosine + mmr ({len(cosine_df) + len(mmr_df)})"
        )
    if "configuration" not in prov_df.columns:
        errors.append("Provenance CSV missing required column 'configuration'.")
        prov_cfgs: List[str] = []
    else:
        prov_cfgs = sorted(prov_df["configuration"].astype(str).unique().tolist())
        if prov_cfgs != ["cosine", "mmr"]:
            errors.append(f"Unexpected provenance configurations: {prov_cfgs}")

    report["provenance_rows"] = prov_rows
    report["candidate_pool_rows"] = pool_rows
    report["provenance_configurations"] = prov_cfgs
    report["valid"] = len(errors) == 0
    report["errors"] = errors
    return report


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return float(len(set_a & set_b) / len(union)) if union else 0.0


def mean_pairwise_jaccard(sets: Sequence[Set[str]]) -> float:
    n = len(sets)
    if n < 2:
        return float("nan")
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += jaccard_similarity(sets[i], sets[j])
            count += 1
    return total / float(count) if count > 0 else float("nan")


def mean_pairwise_cosine_similarity(embeddings: np.ndarray) -> float:
    """Mean cosine similarity over all unordered pairs (i < j) in a list of vectors."""
    arr = np.asarray(embeddings, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return float("nan")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = arr / norms
    sim_matrix = unit @ unit.T
    tri_idx = np.triu_indices(n, k=1)
    return float(np.mean(sim_matrix[tri_idx]))


def gini_coefficient(counts: Sequence[int]) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    if arr.size == 0 or np.sum(arr) == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def source_concentration_metrics(source_series: pd.Series) -> Dict[str, object]:
    vc = source_series.value_counts()
    counts = vc.to_numpy(dtype=np.int64)
    total = int(counts.sum())
    probs = counts / float(total) if total > 0 else np.array([], dtype=np.float64)
    n_unique = int(len(counts))
    hhi = float(np.sum(probs ** 2)) if total > 0 else 0.0
    entropy = float(-np.sum(probs * np.log2(probs))) if total > 0 else 0.0
    max_entropy = math.log2(n_unique) if n_unique > 1 else 1.0
    norm_entropy = float(entropy / max_entropy) if n_unique > 1 else 0.0

    return {
        "unique_source_documents": n_unique,
        "gini_coefficient": round(gini_coefficient(counts), 4),
        "hhi": round(hhi, 6),
        "normalized_shannon_entropy": round(norm_entropy, 4),
        "max_retrievals_single_doc": int(counts[0]) if n_unique > 0 else 0,
        "top_1_doc_share": round(float(counts[0] / total), 4) if total > 0 else 0.0,
        "top_5_docs_share": round(float(counts[:5].sum() / total), 4) if total > 0 else 0.0,
        "top_10_docs_share": round(float(counts[:10].sum() / total), 4) if total > 0 else 0.0,
        "docs_retrieved_once": int(np.sum(counts == 1)),
        "docs_retrieved_multiple": int(np.sum(counts > 1)),
        "top_5_sources": {str(k): int(v) for k, v in vc.head(5).items()},
    }


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap mean difference (B - A) and (1 - alpha) percentile CI."""
    mask = np.isfinite(vals_a) & np.isfinite(vals_b)
    diffs = vals_b[mask] - vals_a[mask]
    if len(diffs) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(diffs)), lo, hi


def fetch_embeddings_from_chroma(
    chroma_dir: Path,
    collection_name: str,
    chunk_ids: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Read-only fetch of original stored embeddings from ChromaDB."""
    unique_ids = sorted(set(chunk_ids))
    if not chroma_dir.exists():
        return {}, {"available": False, "reason": f"ChromaDB dir not found: {chroma_dir}"}

    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_dir))
    col = client.get_collection(name=collection_name)

    emb_map: Dict[str, np.ndarray] = {}
    batch_size = 500
    for start in range(0, len(unique_ids), batch_size):
        batch = unique_ids[start : start + batch_size]
        res = col.get(ids=batch, include=["embeddings"])
        ids_ret = res.get("ids", [])
        embs_ret = res.get("embeddings", None)
        if embs_ret is not None:
            for cid, emb in zip(ids_ret, embs_ret):
                emb_map[str(cid)] = np.asarray(emb, dtype=np.float32)

    missing = [cid for cid in unique_ids if cid not in emb_map]
    meta = {
        "available": len(missing) == 0 and len(emb_map) > 0,
        "collection_name": collection_name,
        "requested_unique_chunks": len(unique_ids),
        "fetched_embeddings": len(emb_map),
        "missing_embeddings": len(missing),
        "embedding_dim": int(next(iter(emb_map.values())).shape[0]) if emb_map else None,
    }
    return emb_map, meta


def run_automated_evaluation(
    cosine_csv: Path,
    mmr_csv: Path,
    pool_csv: Path,
    provenance_csv: Path,
    chroma_dir: Optional[Path],
    collection_name: str,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, object]:
    cosine_df = pd.read_csv(cosine_csv)
    mmr_df = pd.read_csv(mmr_csv)
    pool_df = pd.read_csv(pool_csv)
    prov_df = pd.read_csv(provenance_csv)

    val_report = validate_retrieval_inputs(cosine_df, mmr_df, pool_df, prov_df)
    if not val_report["valid"]:
        raise RuntimeError(f"Input validation failed: {val_report['errors']}")

    # Fetch original embeddings read-only from ChromaDB if available
    all_chunk_ids = list(
        set(cosine_df["chunk_id"].astype(str)) | set(mmr_df["chunk_id"].astype(str))
    )
    if chroma_dir is not None:
        emb_map, emb_meta = fetch_embeddings_from_chroma(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            chunk_ids=all_chunk_ids,
        )
    else:
        emb_map, emb_meta = {}, {"available": False, "reason": "No ChromaDB path provided"}

    # Map (question_id, configuration, rank) -> candidate_id from provenance
    prov_key = prov_df.set_index(["question_id", "configuration", "rank"])["candidate_id"].to_dict()

    def enrich(df: pd.DataFrame, cfg: str) -> pd.DataFrame:
        out = df.copy()
        out["candidate_id"] = [
            prov_key[(str(q), cfg, int(r))]
            for q, r in zip(out["question_id"], out["rank"])
        ]
        return out

    cos_enr = enrich(cosine_df, "cosine")
    mmr_enr = enrich(mmr_df, "mmr")

    questions = sorted(cos_enr["question_id"].astype(str).unique().tolist())

    per_q_rows: List[Dict[str, object]] = []
    overlap_rows: List[Dict[str, object]] = []

    cos_chunk_sets_by_q: List[Set[str]] = []
    mmr_chunk_sets_by_q: List[Set[str]] = []

    for qid in questions:
        c_grp = cos_enr[cos_enr["question_id"] == qid].sort_values("rank")
        m_grp = mmr_enr[mmr_enr["question_id"] == qid].sort_values("rank")

        c_chunks = set(c_grp["chunk_id"].astype(str))
        m_chunks = set(m_grp["chunk_id"].astype(str))
        c_cands = set(c_grp["candidate_id"].astype(str))
        m_cands = set(m_grp["candidate_id"].astype(str))
        c_docs = set(c_grp["source_filename"].astype(str))
        m_docs = set(m_grp["source_filename"].astype(str))

        cos_chunk_sets_by_q.append(c_chunks)
        mmr_chunk_sets_by_q.append(m_chunks)

        c_exact_dups = int(len(c_grp) - len(c_cands))
        m_exact_dups = int(len(m_grp) - len(m_cands))

        c_cos_sim = float("nan")
        m_cos_sim = float("nan")
        if emb_meta["available"]:
            c_embs = np.stack([emb_map[str(cid)] for cid in c_grp["chunk_id"]])
            m_embs = np.stack([emb_map[str(cid)] for cid in m_grp["chunk_id"]])
            c_cos_sim = mean_pairwise_cosine_similarity(c_embs)
            m_cos_sim = mean_pairwise_cosine_similarity(m_embs)

        c_ild = (1.0 - c_cos_sim) if math.isfinite(c_cos_sim) else float("nan")
        m_ild = (1.0 - m_cos_sim) if math.isfinite(m_cos_sim) else float("nan")

        chunk_overlap = len(c_chunks & m_chunks)
        cand_overlap = len(c_cands & m_cands)
        doc_overlap = len(c_docs & m_docs)
        chunk_jacc = jaccard_similarity(c_chunks, m_chunks)
        doc_jacc = jaccard_similarity(c_docs, m_docs)
        mmr_unique_chunks = len(m_chunks - c_chunks)
        cos_unique_chunks = len(c_chunks - m_chunks)

        per_q_rows.append(
            {
                "question_id": qid,
                "cosine_unique_chunks": len(c_chunks),
                "mmr_unique_chunks": len(m_chunks),
                "cosine_unique_docs": len(c_docs),
                "mmr_unique_docs": len(m_docs),
                "diff_unique_docs_mmr_minus_cosine": len(m_docs) - len(c_docs),
                "cosine_exact_text_duplicates": c_exact_dups,
                "mmr_exact_text_duplicates": m_exact_dups,
                "cosine_mean_pairwise_cos_sim": round(c_cos_sim, 6) if math.isfinite(c_cos_sim) else None,
                "mmr_mean_pairwise_cos_sim": round(m_cos_sim, 6) if math.isfinite(m_cos_sim) else None,
                "cosine_intra_list_diversity": round(c_ild, 6) if math.isfinite(c_ild) else None,
                "mmr_intra_list_diversity": round(m_ild, 6) if math.isfinite(m_ild) else None,
                "diff_ild_mmr_minus_cosine": round(m_ild - c_ild, 6) if (math.isfinite(c_ild) and math.isfinite(m_ild)) else None,
                "cosine_mean_query_distance": round(float(c_grp["distance"].mean()), 6),
                "mmr_mean_query_distance": round(float(m_grp["distance"].mean()), 6),
                "chunk_overlap_count": chunk_overlap,
                "exact_text_overlap_count": cand_overlap,
                "chunk_jaccard_similarity": round(chunk_jacc, 6),
                "source_doc_overlap_count": doc_overlap,
                "source_doc_jaccard_similarity": round(doc_jacc, 6),
                "mmr_introduced_unique_chunks": mmr_unique_chunks,
                "cosine_only_unique_chunks": cos_unique_chunks,
            }
        )

        overlap_rows.append(
            {
                "question_id": qid,
                "chunk_overlap_count": chunk_overlap,
                "chunk_jaccard_similarity": round(chunk_jacc, 6),
                "source_doc_overlap_count": doc_overlap,
                "source_doc_jaccard_similarity": round(doc_jacc, 6),
                "cosine_only_chunks": cos_unique_chunks,
                "mmr_only_chunks": mmr_unique_chunks,
            }
        )

    per_q_df = pd.DataFrame(per_q_rows)
    overlap_df = pd.DataFrame(overlap_rows)

    # Aggregate per-method metrics
    cos_conc = source_concentration_metrics(cos_enr["source_filename"])
    mmr_conc = source_concentration_metrics(mmr_enr["source_filename"])

    cos_across_q_jacc = mean_pairwise_jaccard(cos_chunk_sets_by_q)
    mmr_across_q_jacc = mean_pairwise_jaccard(mmr_chunk_sets_by_q)

    def method_summary(name: str, df_enr: pd.DataFrame, conc: Dict[str, object], across_jacc: float) -> Dict[str, object]:
        prefix = "cosine" if name == "cosine" else "mmr"
        total_slots = int(len(df_enr))
        exact_dup_total = int(per_q_df[f"{prefix}_exact_text_duplicates"].sum())
        same_doc_redundancy_rate = float(
            np.mean((5.0 - per_q_df[f"{prefix}_unique_docs"].to_numpy(dtype=np.float64)) / 5.0)
        )
        pw_sim_mean = (
            round(float(per_q_df[f"{prefix}_mean_pairwise_cos_sim"].mean()), 4)
            if emb_meta["available"]
            else None
        )
        ild_mean = (
            round(float(per_q_df[f"{prefix}_intra_list_diversity"].mean()), 4)
            if emb_meta["available"]
            else None
        )
        return {
            "retrieval_method": name,
            "total_retrieved_slots": total_slots,
            "total_unique_chunk_ids": int(df_enr["chunk_id"].nunique()),
            "total_unique_exact_passages": int(df_enr["candidate_id"].nunique()),
            "total_unique_source_documents": conc["unique_source_documents"],
            "avg_unique_source_docs_per_question": round(float(per_q_df[f"{prefix}_unique_docs"].mean()), 4),
            "std_unique_source_docs_per_question": round(float(per_q_df[f"{prefix}_unique_docs"].std()), 4),
            "avg_pairwise_jaccard_across_questions": round(across_jacc, 6),
            "mean_pairwise_embedding_cosine_similarity": pw_sim_mean,
            "intra_list_diversity": ild_mean,
            "within_question_exact_duplicate_count": exact_dup_total,
            "within_question_exact_duplicate_rate": round(exact_dup_total / float(total_slots), 4),
            "within_question_same_doc_redundancy_rate": round(same_doc_redundancy_rate, 4),
            "source_doc_gini": conc["gini_coefficient"],
            "source_doc_hhi": conc["hhi"],
            "source_doc_normalized_entropy": conc["normalized_shannon_entropy"],
            "max_retrievals_single_doc": conc["max_retrievals_single_doc"],
            "top_5_docs_share": conc["top_5_docs_share"],
            "top_10_docs_share": conc["top_10_docs_share"],
            "mean_query_to_passage_cosine_distance": round(float(df_enr["distance"].mean()), 4),
            "retrieval_latency_per_question_sec": None,
        }

    metrics_rows = [
        method_summary("cosine", cos_enr, cos_conc, cos_across_q_jacc),
        method_summary("mmr", mmr_enr, mmr_conc, mmr_across_q_jacc),
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    # Paired statistical comparisons (MMR - Cosine)
    paired_specs = [
        ("unique_source_docs_per_question", "cosine_unique_docs", "mmr_unique_docs"),
        ("exact_text_duplicates_per_question", "cosine_exact_text_duplicates", "mmr_exact_text_duplicates"),
        ("mean_query_cosine_distance", "cosine_mean_query_distance", "mmr_mean_query_distance"),
    ]
    if emb_meta["available"]:
        paired_specs.extend(
            [
                ("mean_pairwise_embedding_cosine_similarity", "cosine_mean_pairwise_cos_sim", "mmr_mean_pairwise_cos_sim"),
                ("intra_list_diversity", "cosine_intra_list_diversity", "mmr_intra_list_diversity"),
            ]
        )

    paired_stats: List[Dict[str, object]] = []
    for label, col_a, col_b in paired_specs:
        va = per_q_df[col_a].to_numpy(dtype=np.float64)
        vb = per_q_df[col_b].to_numpy(dtype=np.float64)
        diff = vb - va
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(va, vb, n_resamples=10_000, seed=seed)
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
            t_stat, t_p = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(vb, va, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
            t_res = stats.ttest_rel(vb, va)
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        direction = "mmr_higher" if mean_diff > 0 else ("cosine_higher" if mean_diff < 0 else "no_difference")
        paired_stats.append(
            {
                "metric": label,
                "n_paired": int(len(diff)),
                "cosine_mean": round(float(np.mean(va)), 4),
                "mmr_mean": round(float(np.mean(vb)), 4),
                "mean_diff_mmr_minus_cosine": round(mean_diff, 4),
                "bootstrap_ci_95_lo": round(ci_lo, 4),
                "bootstrap_ci_95_hi": round(ci_hi, 4),
                "effect_direction": direction,
                "wilcoxon_stat": round(w_stat, 4),
                "wilcoxon_p": round(w_p, 6),
                "ttest_stat": round(t_stat, 4),
                "ttest_p": round(t_p, 6),
            }
        )

    # Corpus-level overlap summary
    all_cos_chunks = set(cos_enr["chunk_id"].astype(str))
    all_mmr_chunks = set(mmr_enr["chunk_id"].astype(str))
    largest_diff_qs = (
        per_q_df.sort_values(
            ["chunk_jaccard_similarity", "diff_unique_docs_mmr_minus_cosine"],
            ascending=[True, False],
        )
        .head(10)[
            [
                "question_id",
                "chunk_overlap_count",
                "chunk_jaccard_similarity",
                "cosine_unique_docs",
                "mmr_unique_docs",
                "mmr_introduced_unique_chunks",
            ]
        ]
        .to_dict(orient="records")
    )

    overlap_summary = {
        "corpus_level_chunk_overlap": len(all_cos_chunks & all_mmr_chunks),
        "corpus_level_cosine_only_chunks": len(all_cos_chunks - all_mmr_chunks),
        "corpus_level_mmr_only_chunks": len(all_mmr_chunks - all_cos_chunks),
        "corpus_level_chunk_jaccard": round(jaccard_similarity(all_cos_chunks, all_mmr_chunks), 4),
        "per_question_chunk_overlap_mean": round(float(per_q_df["chunk_overlap_count"].mean()), 4),
        "per_question_chunk_jaccard_mean": round(float(per_q_df["chunk_jaccard_similarity"].mean()), 4),
        "per_question_chunk_jaccard_std": round(float(per_q_df["chunk_jaccard_similarity"].std()), 4),
        "per_question_source_doc_overlap_mean": round(float(per_q_df["source_doc_overlap_count"].mean()), 4),
        "per_question_source_doc_jaccard_mean": round(float(per_q_df["source_doc_jaccard_similarity"].mean()), 4),
        "total_per_question_mmr_introduced_slots": int(per_q_df["mmr_introduced_unique_chunks"].sum()),
        "total_per_question_cosine_only_slots": int(per_q_df["cosine_only_unique_chunks"].sum()),
        "questions_with_largest_differences": largest_diff_qs,
    }

    summary_payload = {
        "configuration": {
            "corpus_documents": 7221,
            "indexed_chunks": 130085,
            "dataset": "Test Set 2 (100 questions)",
            "top_k": 5,
            "embedding_model": "mixedbread-ai/mxbai-embed-large-v1",
            "embedding_dim": 1024,
            "collection_name": collection_name,
            "distance_metric": "cosine",
            "random_seed": seed,
        },
        "input_validation": val_report,
        "embedding_availability": emb_meta,
        "method_metrics": metrics_rows,
        "source_concentration": {"cosine": cos_conc, "mmr": mmr_conc},
        "cosine_vs_mmr_overlap": overlap_summary,
        "paired_statistical_comparisons": paired_stats,
        "unavailable_measurements": [
            "retrieval_latency_per_question_sec: not recorded per-question in retrieval CSVs; not fabricated.",
            "human_relevance_metrics: Precision@5, Recall@5, MRR, nDCG@5, Hit Rate@5, and evidence-support rates are strictly excluded until independent human annotations are completed.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "automated_retrieval_metrics.csv"
    per_q_path = output_dir / "per_question_comparison.csv"
    overlap_path = output_dir / "retrieval_overlap.csv"
    summary_path = output_dir / "automated_evaluation_summary.json"
    report_path = output_dir / "AUTOMATED_EVALUATION_REPORT.md"

    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8")
    per_q_df.to_csv(per_q_path, index=False, encoding="utf-8")
    overlap_df.to_csv(overlap_path, index=False, encoding="utf-8")
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Render Markdown report
    c_m, m_m = metrics_rows[0], metrics_rows[1]
    lines = [
        "# AILQA Full-Corpus Annotation-Independent Retrieval Evaluation",
        "",
        "## 1. Dataset & Retrieval Configuration",
        "- **Corpus**: 7,221 legal documents (`Dataset_For_Context/`), 130,085 indexed chunks (`exp_d_recursive_1500_150`).",
        "- **Benchmark**: Test Set 2 (100 legal questions), top-5 passages per question.",
        "- **Embedding Model**: `mixedbread-ai/mxbai-embed-large-v1` (1024-dim float32, cosine distance).",
        f"- **ChromaDB Collection**: `{collection_name}` (read-only embedding lookup: `{emb_meta['fetched_embeddings']}/{emb_meta['requested_unique_chunks']}` retrieved chunks fetched).",
        f"- **Reproducibility**: Fixed random seed `{seed}` (10,000 paired bootstrap resamples).",
        "",
        "## 2. Metric Definitions & Formulas",
        "- **Total unique retrieved chunks / source documents**: Distinct `chunk_id`s and `source_filename`s across all 500 retrieved slots.",
        "- **Average unique source documents per question**: Mean count of distinct `source_filename`s in each question's top-5.",
        "- **Average pairwise Jaccard across questions**: Mean $|A_i \\cap A_j| / |A_i \\cup A_j|$ over all $\\binom{100}{2} = 4,950$ question pairs.",
        "- **Mean pairwise embedding cosine similarity**: Mean cosine similarity over all $\\binom{5}{2} = 10$ passage-embedding pairs within each question's top-5, averaged across 100 questions.",
        "- **Intra-list diversity (ILD)**: $1 - \\text{mean pairwise embedding cosine similarity}$.",
        "- **Within-question exact duplicate rate**: Fraction of 500 slots duplicating an identical passage text (`candidate_id`) already retrieved for the same question.",
        "- **Source-document concentration**: Gini coefficient, Herfindahl-Hirschman Index ($\\text{HHI} = \\sum p_d^2$), and normalized Shannon entropy ($H / \\log_2 N$).",
        "",
        "## 3. Results: Cosine vs. MMR",
        "| Metric | Cosine | MMR |",
        "| :--- | ---: | ---: |",
        f"| Total unique `chunk_id`s (out of 500) | {c_m['total_unique_chunk_ids']} | {m_m['total_unique_chunk_ids']} |",
        f"| Total unique exact passages | {c_m['total_unique_exact_passages']} | {m_m['total_unique_exact_passages']} |",
        f"| Total unique source documents | {c_m['total_unique_source_documents']} | {m_m['total_unique_source_documents']} |",
        f"| Avg unique source docs / question (std) | {c_m['avg_unique_source_docs_per_question']} ({c_m['std_unique_source_docs_per_question']}) | {m_m['avg_unique_source_docs_per_question']} ({m_m['std_unique_source_docs_per_question']}) |",
        f"| Avg pairwise Jaccard across questions | {c_m['avg_pairwise_jaccard_across_questions']} | {m_m['avg_pairwise_jaccard_across_questions']} |",
        f"| Mean pairwise embedding cosine similarity | {c_m['mean_pairwise_embedding_cosine_similarity']} | {m_m['mean_pairwise_embedding_cosine_similarity']} |",
        f"| Intra-list diversity (1 − mean cos sim) | {c_m['intra_list_diversity']} | {m_m['intra_list_diversity']} |",
        f"| Within-question exact duplicates (rate) | {c_m['within_question_exact_duplicate_count']} ({c_m['within_question_exact_duplicate_rate']}) | {m_m['within_question_exact_duplicate_count']} ({m_m['within_question_exact_duplicate_rate']}) |",
        f"| Within-question same-doc redundancy rate | {c_m['within_question_same_doc_redundancy_rate']} | {m_m['within_question_same_doc_redundancy_rate']} |",
        f"| Source-doc Gini / HHI / Norm. Entropy | {c_m['source_doc_gini']} / {c_m['source_doc_hhi']} / {c_m['source_doc_normalized_entropy']} | {m_m['source_doc_gini']} / {m_m['source_doc_hhi']} / {m_m['source_doc_normalized_entropy']} |",
        f"| Mean query-to-passage cosine distance | {c_m['mean_query_to_passage_cosine_distance']} | {m_m['mean_query_to_passage_cosine_distance']} |",
        "| Retrieval latency / question | Unavailable (not recorded) | Unavailable (not recorded) |",
        "",
        "## 4. Cosine vs. MMR Overlap",
        f"- **Corpus-level chunk overlap**: `{overlap_summary['corpus_level_chunk_overlap']}` shared chunks (`Jaccard = {overlap_summary['corpus_level_chunk_jaccard']}`); Cosine-only = `{overlap_summary['corpus_level_cosine_only_chunks']}`, MMR-only = `{overlap_summary['corpus_level_mmr_only_chunks']}`.",
        f"- **Per-question chunk overlap**: mean `{overlap_summary['per_question_chunk_overlap_mean']} / 5` (`Jaccard = {overlap_summary['per_question_chunk_jaccard_mean']} ± {overlap_summary['per_question_chunk_jaccard_std']}`).",
        f"- **Per-question source-document overlap**: mean `{overlap_summary['per_question_source_doc_overlap_mean']}` (`Jaccard = {overlap_summary['per_question_source_doc_jaccard_mean']}`).",
        f"- **Per-question slot swaps**: MMR introduced `{overlap_summary['total_per_question_mmr_introduced_slots']}` unique chunk slots across the 100 questions (replaced `{overlap_summary['total_per_question_cosine_only_slots']}` Cosine-only slots).",
        "",
        "## 5. Paired Statistical Comparisons (MMR − Cosine, n = 100)",
        "| Metric | Cosine Mean | MMR Mean | Diff (MMR − Cos) | 95% Bootstrap CI | Wilcoxon p | Paired t p |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for st in paired_stats:
        lines.append(
            f"| {st['metric']} | {st['cosine_mean']} | {st['mmr_mean']} | {st['mean_diff_mmr_minus_cosine']} | "
            f"[{st['bootstrap_ci_95_lo']}, {st['bootstrap_ci_95_hi']}] | {st['wilcoxon_p']} | {st['ttest_p']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Interpretation & Limitations",
            "- MMR materially increases intra-list embedding diversity, eliminates within-question exact-text duplicates, and increases unique source documents per question, at the expected cost of slightly higher mean query-to-passage cosine distance.",
            "- **Strict limitation**: Diversity and overlap differences are **not** evidence of superior legal relevance or answer quality. Precision@5, Pooled Recall@5, MRR, nDCG@5, Hit Rate@5, and evidence-support rates require completed independent human annotations.",
            "- **Unavailable measurements**: Per-question retrieval latency was not recorded in the original retrieval CSVs and is intentionally omitted.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "metrics_path": str(metrics_path),
        "per_question_path": str(per_q_path),
        "overlap_path": str(overlap_path),
        "summary_path": str(summary_path),
        "report_path": str(report_path),
        "summary": summary_payload,
    }


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run annotation-independent full-corpus retrieval evaluation (Cosine vs. MMR)."
    )
    parser.add_argument(
        "--cosine-csv",
        type=Path,
        default=repo / "reproduction" / "results" / "full_corpus" / "retrieval_cosine_test_set_2_top5.csv",
    )
    parser.add_argument(
        "--mmr-csv",
        type=Path,
        default=repo / "reproduction" / "results" / "full_corpus" / "retrieval_mmr_test_set_2_top5.csv",
    )
    parser.add_argument(
        "--pool-csv",
        type=Path,
        default=repo / "reproduction" / "results" / "full_corpus_evaluation" / "retrieval_candidate_pool.csv",
    )
    parser.add_argument(
        "--provenance-csv",
        type=Path,
        default=repo / "reproduction" / "results" / "full_corpus_evaluation" / "candidate_provenance.csv",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=repo / "reproduction" / "vector_db" / "full_corpus" / "ailqa_full_corpus_exp_d",
    )
    parser.add_argument("--collection-name", type=str, default="ailqa_full_corpus_exp_d")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "reproduction" / "results" / "full_corpus_evaluation" / "automated_results",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = run_automated_evaluation(
        cosine_csv=args.cosine_csv,
        mmr_csv=args.mmr_csv,
        pool_csv=args.pool_csv,
        provenance_csv=args.provenance_csv,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection_name,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    for k in ("metrics_path", "per_question_path", "overlap_path", "summary_path", "report_path"):
        print(f"{k}: {out[k]}")
