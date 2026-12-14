"""
Evaluate human-judged retrieval quality across Original A, Original B, and
Experimental D after blinded human annotations are completed and validated.

Refuses to compute final metrics if annotations fail strict validation or contain
missing judgments. Implements:
  - Precision@5, Pooled Recall@5, MRR, nDCG@5, Hit Rate@5
  - Strict & inclusive evidence-support, contradiction, and insufficient-info rates
  - Inter-annotator agreement (quadratic weighted Cohen's kappa for relevance;
    unweighted Cohen's kappa and percent agreement for evidence_support)
  - Paired bootstrap 95% CIs, Wilcoxon signed-rank tests, secondary paired t-tests,
    and Holm-Bonferroni correction across pairwise configuration comparisons.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from validate_retrieval_annotations import (  # noqa: E402
    VALID_EVIDENCE_LABELS,
    VALID_RELEVANCE_SCORES,
    validate_annotations,
)


RELEVANCE_THRESHOLD = 2  # relevance_score >= 2 counts as binary relevant
TOP_K = 5


def dcg_at_k(relevances: Sequence[float], k: int = TOP_K) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += (2.0 ** float(rel) - 1.0) / math.log2(idx + 1.0)
    return total


def dcg_at_ranks(
    relevances: Sequence[float],
    ranks: Sequence[int],
    k: int = TOP_K,
) -> float:
    """Compute DCG@k using each candidate's original retrieval rank (no rank compression)."""
    total = 0.0
    for rel, rank in zip(relevances, ranks):
        if rank <= k:
            total += (2.0 ** float(rel) - 1.0) / math.log2(float(rank) + 1.0)
    return total


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if math.isnan(p):
            adjusted[orig_idx] = float("nan")
            continue
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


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


def compute_inter_annotator_agreement(ann_df: pd.DataFrame) -> Dict[str, object]:
    annotators = sorted(ann_df["annotator_id"].unique().tolist())
    if len(annotators) < 2:
        return {
            "num_annotators": len(annotators),
            "annotators": annotators,
            "note": "Inter-annotator agreement requires at least 2 annotators.",
            "pairs": [],
        }

    pairs_out = []
    for a1, a2 in itertools.combinations(annotators, 2):
        df1 = ann_df[ann_df["annotator_id"] == a1][
            ["question_id", "candidate_id", "relevance_score", "evidence_support"]
        ]
        df2 = ann_df[ann_df["annotator_id"] == a2][
            ["question_id", "candidate_id", "relevance_score", "evidence_support"]
        ]
        merged = df1.merge(df2, on=["question_id", "candidate_id"], suffixes=("_1", "_2"))
        if merged.empty:
            continue
        rel1 = merged["relevance_score_1"].astype(int).to_numpy()
        rel2 = merged["relevance_score_2"].astype(int).to_numpy()
        ev1 = merged["evidence_support_1"].str.lower().to_numpy()
        ev2 = merged["evidence_support_2"].str.lower().to_numpy()

        rel_labels = sorted(VALID_RELEVANCE_SCORES)
        ev_labels = sorted(VALID_EVIDENCE_LABELS)

        rel_kappa_raw = float(
            cohen_kappa_score(rel1, rel2, labels=rel_labels, weights="quadratic")
        )
        ev_kappa_raw = float(cohen_kappa_score(ev1, ev2, labels=ev_labels))
        ev_pct = float(np.mean(ev1 == ev2))

        rel_kappa = round(rel_kappa_raw, 4) if math.isfinite(rel_kappa_raw) else None
        ev_kappa = round(ev_kappa_raw, 4) if math.isfinite(ev_kappa_raw) else None

        pair_entry: Dict[str, object] = {
            "annotator_1": a1,
            "annotator_2": a2,
            "shared_candidates": int(len(merged)),
            "relevance_weighted_cohen_kappa_quadratic": rel_kappa,
            "evidence_cohen_kappa_unweighted": ev_kappa,
            "evidence_percent_agreement": round(ev_pct, 4),
        }
        if rel_kappa is None or ev_kappa is None:
            pair_entry["note"] = (
                "Undefined kappa serialized as null due to degenerate label distribution "
                "(e.g., all shared judgments fall into a single label)."
            )
        pairs_out.append(pair_entry)

    return {
        "num_annotators": len(annotators),
        "annotators": annotators,
        "pairs": pairs_out,
    }


def aggregate_annotations(ann_df: pd.DataFrame) -> pd.DataFrame:
    """
    If multiple annotators judged the same candidate, aggregate relevance via
    the unrounded float median (scores are NOT silently rounded; e.g., a
    two-annotator split of 1 and 2 yields 1.5, which is below the binary
    relevance threshold of 2). Adjudication is recommended for two-annotator
    disagreements around the relevance threshold.

    Evidence support is aggregated via majority vote, with ties broken
    conservatively by priority: 'insufficient information' < 'partially supports'
    < 'contradicts' < 'supports'. For a single annotator, returns exact labels.
    """
    df = ann_df.copy()
    df["relevance_score"] = df["relevance_score"].astype(int)
    df["evidence_support"] = df["evidence_support"].str.strip().str.lower()

    if df["annotator_id"].nunique() == 1:
        return df[["question_id", "candidate_id", "relevance_score", "evidence_support"]].copy()

    priority = {
        "insufficient information": 0,
        "partially supports": 1,
        "contradicts": 2,
        "supports": 3,
    }

    rows = []
    for (qid, cid), grp in df.groupby(["question_id", "candidate_id"]):
        rel_med = float(np.median(grp["relevance_score"]))
        vc = grp["evidence_support"].value_counts()
        top_count = vc.iloc[0]
        tied = [lbl for lbl, cnt in vc.items() if cnt == top_count]
        chosen_ev = sorted(tied, key=lambda x: priority.get(x, 0))[0]
        rows.append(
            {
                "question_id": qid,
                "candidate_id": cid,
                "relevance_score": rel_med,
                "evidence_support": chosen_ev,
            }
        )
    return pd.DataFrame(rows)


def evaluate_retrieval(
    annotations_path: Path,
    pool_path: Path,
    provenance_path: Path,
    output_dir: Path,
    k: int = TOP_K,
) -> Dict[str, object]:
    rep = validate_annotations(
        annotation_path=annotations_path,
        pool_path=pool_path,
        allow_incomplete=False,
    )
    if not rep.is_valid:
        raise RuntimeError(
            f"Cannot compute final metrics: annotation validation failed "
            f"(completed={rep.completed_rows}/{rep.total_rows}, errors={rep.errors[:5]})."
        )

    ann_df = pd.read_csv(annotations_path, dtype=str, keep_default_na=False)
    prov_df = pd.read_csv(provenance_path)

    agreement = compute_inter_annotator_agreement(ann_df)
    judgments = aggregate_annotations(ann_df)

    # Pooled ideal DCG@k and pooled relevant count per question (NOT corpus-wide recall)
    pooled_stats: Dict[str, Tuple[int, float]] = {}
    for qid, qgrp in judgments.groupby("question_id"):
        rels = sorted(qgrp["relevance_score"].tolist(), reverse=True)
        n_rel = sum(1 for r in rels if r >= RELEVANCE_THRESHOLD)
        idcg = dcg_at_k(rels, k=k)
        pooled_stats[str(qid)] = (n_rel, idcg)

    merged = prov_df.merge(judgments, on=["question_id", "candidate_id"], how="left")
    if merged["relevance_score"].isna().any():
        raise RuntimeError("Missing judgments after joining provenance with annotations.")

    per_q_rows: List[Dict[str, object]] = []
    for (cfg, qid), grp in merged.groupby(["configuration", "question_id"]):
        # Deduplicate exact candidate_id within a single configuration's top-k while
        # preserving each candidate's original retrieval rank (no rank compression).
        grp_sorted = (
            grp[grp["rank"] <= k]
            .sort_values("rank", kind="mergesort")
            .drop_duplicates(subset=["candidate_id"], keep="first")
        )
        n_unique = len(grp_sorted)
        ranks = grp_sorted["rank"].astype(int).tolist()
        rels = grp_sorted["relevance_score"].tolist()
        evs = grp_sorted["evidence_support"].tolist()

        rel_flags = [1 if r >= RELEVANCE_THRESHOLD else 0 for r in rels]
        n_rel_retrieved = sum(rel_flags)

        # Precision@k uses fixed denominator k (standard IR definition)
        precision_at_k = n_rel_retrieved / float(k)

        pooled_rel_total, pooled_idcg = pooled_stats[str(qid)]
        pooled_recall_at_k = (
            (n_rel_retrieved / float(pooled_rel_total)) if pooled_rel_total > 0 else float("nan")
        )

        mrr = 0.0
        for orig_rank, flag in zip(ranks, rel_flags):
            if flag == 1:
                mrr = 1.0 / float(orig_rank)
                break

        dcg = dcg_at_ranks(rels, ranks, k=k)
        ndcg_at_k = (dcg / pooled_idcg) if pooled_idcg > 0 else 0.0
        hit_rate_at_k = 1.0 if n_rel_retrieved > 0 else 0.0

        denom_ev = float(n_unique) if n_unique > 0 else float(k)
        strict_support = sum(1 for e in evs if e == "supports") / denom_ev
        inclusive_support = (
            sum(1 for e in evs if e in {"supports", "partially supports"}) / denom_ev
        )
        contradiction_rate = sum(1 for e in evs if e == "contradicts") / denom_ev
        insufficient_rate = (
            sum(1 for e in evs if e == "insufficient information") / denom_ev
        )

        per_q_rows.append(
            {
                "configuration": cfg,
                "question_id": qid,
                "unique_candidates_in_top_k": n_unique,
                "pooled_relevant_total": pooled_rel_total,
                "precision_at_5": precision_at_k,
                "pooled_recall_at_5": pooled_recall_at_k,
                "mrr": mrr,
                "ndcg_at_5": ndcg_at_k,
                "hit_rate_at_5": hit_rate_at_k,
                "strict_support_rate": strict_support,
                "inclusive_support_rate": inclusive_support,
                "contradiction_rate": contradiction_rate,
                "insufficient_info_rate": insufficient_rate,
            }
        )

    per_q_df = pd.DataFrame(per_q_rows).sort_values(["configuration", "question_id"]).reset_index(drop=True)

    metric_cols = [
        "precision_at_5",
        "pooled_recall_at_5",
        "mrr",
        "ndcg_at_5",
        "hit_rate_at_5",
        "strict_support_rate",
        "inclusive_support_rate",
        "contradiction_rate",
        "insufficient_info_rate",
    ]

    summary_rows = []
    for cfg, grp in per_q_df.groupby("configuration"):
        row = {"configuration": cfg, "num_questions": int(len(grp))}
        for col in metric_cols:
            row[f"{col}_mean"] = round(float(grp[col].mean(skipna=True)), 4)
            row[f"{col}_std"] = round(float(grp[col].std(skipna=True)), 4)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    # Pairwise statistical tests with Holm-Bonferroni correction per metric
    configs = sorted(per_q_df["configuration"].unique().tolist())
    pairwise_rows: List[Dict[str, object]] = []
    for col in metric_cols:
        raw_p_wilcoxon: List[float] = []
        raw_p_ttest: List[float] = []
        temp_entries: List[Dict[str, object]] = []

        for c1, c2 in itertools.combinations(configs, 2):
            s1 = per_q_df[per_q_df["configuration"] == c1].set_index("question_id")[col]
            s2 = per_q_df[per_q_df["configuration"] == c2].set_index("question_id")[col]
            aligned = pd.concat([s1, s2], axis=1, keys=["a", "b"]).dropna()
            va = aligned["a"].to_numpy(dtype=np.float64)
            vb = aligned["b"].to_numpy(dtype=np.float64)
            diff = vb - va

            mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(va, vb)

            if len(diff) == 0 or np.allclose(diff, 0.0):
                w_stat, w_p = 0.0, 1.0
                t_stat, t_p = 0.0, 1.0
            else:
                w_res = stats.wilcoxon(vb, va, zero_method="wilcox")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
                t_res = stats.ttest_rel(vb, va)
                t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)

            raw_p_wilcoxon.append(w_p)
            raw_p_ttest.append(t_p)
            temp_entries.append(
                {
                    "metric": col,
                    "config_a": c1,
                    "config_b": c2,
                    "n_paired": int(len(aligned)),
                    "mean_diff_b_minus_a": round(mean_diff, 4),
                    "bootstrap_ci_95_lo": round(ci_lo, 4),
                    "bootstrap_ci_95_hi": round(ci_hi, 4),
                    "wilcoxon_stat": round(w_stat, 4),
                    "wilcoxon_p_raw": round(w_p, 6),
                    "ttest_stat": round(t_stat, 4),
                    "ttest_p_raw": round(t_p, 6),
                }
            )

        adj_w = holm_adjust(raw_p_wilcoxon)
        adj_t = holm_adjust(raw_p_ttest)
        for entry, pw, pt in zip(temp_entries, adj_w, adj_t):
            entry["wilcoxon_p_holm"] = round(pw, 6)
            entry["ttest_p_holm"] = round(pt, 6)
            pairwise_rows.append(entry)

    pairwise_df = pd.DataFrame(pairwise_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.csv"
    per_q_path = output_dir / "per_question_metrics.csv"
    pairwise_path = output_dir / "pairwise_statistics.csv"
    agreement_path = output_dir / "agreement_summary.json"

    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    per_q_df.to_csv(per_q_path, index=False, encoding="utf-8")
    pairwise_df.to_csv(pairwise_path, index=False, encoding="utf-8")
    agreement_path.write_text(
        json.dumps(agreement, indent=2, allow_nan=False), encoding="utf-8"
    )

    return {
        "summary_path": str(summary_path),
        "per_question_path": str(per_q_path),
        "pairwise_path": str(pairwise_path),
        "agreement_path": str(agreement_path),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    eval_dir = default_repo / "reproduction" / "results" / "retrieval_evaluation"
    parser = argparse.ArgumentParser(
        description="Compute human-judged retrieval metrics after annotations are completed."
    )
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--pool", type=Path, default=eval_dir / "retrieval_candidate_pool.csv")
    parser.add_argument("--provenance", type=Path, default=eval_dir / "candidate_provenance.csv")
    parser.add_argument("--output-dir", type=Path, default=eval_dir / "final_metrics")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = evaluate_retrieval(
        annotations_path=args.annotations,
        pool_path=args.pool,
        provenance_path=args.provenance,
        output_dir=args.output_dir,
    )
    for k, v in out.items():
        print(f"{k}: {v}")
