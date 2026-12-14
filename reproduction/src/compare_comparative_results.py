"""
Statistical and comparative analysis across the 2x2 AILQA comparative RAG
experiments (E1: cosine_top2, E2: cosine_top5, E3: mmr_top2, E4: mmr_top5).

Implements:
  - Paired per-question bootstrap 95% CIs, Wilcoxon signed-rank tests, paired
    t-tests, and Holm-Bonferroni correction for per-question metrics.
  - Paired bootstrap resampling with `corpus_bleu` recomputed for each resample
    (never applying a per-question test directly to corpus BLEU).

Generates under `reproduction/comparative_experiments/`:
  - COMPARATIVE_RESULTS.csv
  - CATEGORY_COMPARISON.csv
  - PAIRED_STATISTICAL_TESTS.csv
  - COMPARATIVE_EXPERIMENT_REPORT.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from evaluate_human_retrieval import holm_adjust, paired_bootstrap_ci  # noqa: E402
from evaluate_qa_answers import configure_nltk_data, tokenize_text  # noqa: E402

PRIMARY_CONTRASTS: List[Tuple[str, str]] = [
    ("cosine_top2", "mmr_top2"),
    ("cosine_top5", "mmr_top5"),
    ("cosine_top2", "cosine_top5"),
    ("mmr_top2", "mmr_top5"),
]

PER_Q_METRICS = [
    "rouge_1_f1",
    "rouge_2_f1",
    "rouge_l_f1",
    "sentence_bleu_smoothed",
    "meteor_corrected",
    "mpnet_cosine_similarity",
]


def paired_corpus_bleu_bootstrap(
    references: Sequence[str],
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired bootstrap test for Corpus BLEU (B - A), recomputing `corpus_bleu`
    on each resampled set of aligned question indices.
    """
    n = len(references)
    if n == 0:
        return {
            "bleu_a": float("nan"),
            "bleu_b": float("nan"),
            "diff_b_minus_a": float("nan"),
            "ci_95_lo": float("nan"),
            "ci_95_hi": float("nan"),
            "p_value_two_sided": float("nan"),
        }

    smoother = SmoothingFunction().method1
    tok_refs = [[tokenize_text(r)] for r in references]
    tok_a = [tokenize_text(h) for h in hyps_a]
    tok_b = [tokenize_text(h) for h in hyps_b]

    obs_a = float(corpus_bleu(tok_refs, tok_a, smoothing_function=smoother))
    obs_b = float(corpus_bleu(tok_refs, tok_b, smoothing_function=smoother))
    obs_diff = obs_b - obs_a

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        r_sub = [tok_refs[i] for i in idx]
        a_sub = [tok_a[i] for i in idx]
        b_sub = [tok_b[i] for i in idx]
        ba = float(corpus_bleu(r_sub, a_sub, smoothing_function=smoother))
        bb = float(corpus_bleu(r_sub, b_sub, smoothing_function=smoother))
        boot_diffs[b] = bb - ba

    lo = float(np.percentile(boot_diffs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value (proportion crossing 0)
    p_le = float(np.mean(boot_diffs <= 0.0))
    p_ge = float(np.mean(boot_diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "bleu_a": round(obs_a, 6),
        "bleu_b": round(obs_b, 6),
        "diff_b_minus_a": round(obs_diff, 6),
        "ci_95_lo": round(lo, 6),
        "ci_95_hi": round(hi, 6),
        "p_value_two_sided": round(p_two, 6),
    }


def generate_comparative_analysis(
    repo_root: Path,
    config_names: Sequence[str] = ("cosine_top2", "cosine_top5", "mmr_top2", "mmr_top5"),
    seed: int = 42,
    bleu_resamples: int = 2000,
) -> Dict[str, str]:
    configure_nltk_data(repo_root / "reproduction" / "nltk_data")
    comp_base = repo_root / "reproduction" / "results" / "qa_pipeline" / "comparative"
    eval_base = comp_base / "evaluation"
    out_dir = repo_root / "reproduction" / "comparative_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_rows: List[Dict[str, Any]] = []
    cat_rows: List[Dict[str, Any]] = []
    pq_by_cfg: Dict[str, pd.DataFrame] = {}
    ds_by_cfg: Dict[str, pd.DataFrame] = {}

    for cname in config_names:
        ov = json.loads((eval_base / cname / "overall_metrics.json").read_text(encoding="utf-8"))
        gen_meta = json.loads((comp_base / cname / f"{cname}_metadata.json").read_text(encoding="utf-8"))
        pq = pd.read_csv(eval_base / cname / "per_question_metrics.csv")
        ds = pd.read_csv(eval_base / cname / "evaluation_dataset.csv")
        cat = pd.read_csv(eval_base / cname / "category_metrics.csv")

        pq_by_cfg[cname] = pq
        ds_by_cfg[cname] = ds

        valid_ds = ds[ds["eval_included"] == True]
        gw = valid_ds["generated_answer"].astype(str).apply(lambda s: len(s.split()))
        row = {
            "config": cname,
            "retrieval_method": gen_meta["retrieval_method"],
            "context_top_k": gen_meta["context_top_k"],
            "valid_n": ov["valid_n"],
            "excluded_n": ov["excluded_n"],
            "mean_answer_words": round(float(gw.mean()), 1),
            "total_elapsed_sec": gen_meta["total_elapsed_sec"],
            "corpus_bleu_smoothed": ov["corpus_bleu_smoothed"],
        }
        for m in PER_Q_METRICS:
            row[f"{m}_mean"] = ov[f"{m}_mean"]
            row[f"{m}_std"] = ov[f"{m}_std"]
        overall_rows.append(row)

        cat_copy = cat.copy()
        cat_copy.insert(0, "config", cname)
        cat_rows.extend(cat_copy.to_dict(orient="records"))

    # Paired statistical tests across the 4 primary contrasts
    stat_rows: List[Dict[str, Any]] = []
    for metric in PER_Q_METRICS:
        raw_w: List[float] = []
        raw_t: List[float] = []
        entries: List[Dict[str, Any]] = []
        for c1, c2 in PRIMARY_CONTRASTS:
            df1 = pq_by_cfg[c1][pq_by_cfg[c1]["eval_included"] == True].set_index("question_id")[metric]
            df2 = pq_by_cfg[c2][pq_by_cfg[c2]["eval_included"] == True].set_index("question_id")[metric]
            aligned = pd.concat([df1, df2], axis=1, keys=["a", "b"]).dropna()
            va = aligned["a"].to_numpy(dtype=np.float64)
            vb = aligned["b"].to_numpy(dtype=np.float64)
            diff = vb - va
            mean_d, lo, hi = paired_bootstrap_ci(va, vb, n_resamples=10_000, seed=seed)
            if len(diff) == 0 or np.allclose(diff, 0.0):
                w_stat, w_p, t_stat, t_p = 0.0, 1.0, 0.0, 1.0
            else:
                w_res = stats.wilcoxon(vb, va, zero_method="wilcox")
                t_res = stats.ttest_rel(vb, va)
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
                t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
            raw_w.append(w_p)
            raw_t.append(t_p)
            entries.append(
                {
                    "metric": metric,
                    "config_a": c1,
                    "config_b": c2,
                    "n_paired": int(len(aligned)),
                    "mean_diff_b_minus_a": round(mean_d, 6),
                    "bootstrap_ci_95_lo": round(lo, 6),
                    "bootstrap_ci_95_hi": round(hi, 6),
                    "wilcoxon_stat": round(w_stat, 4),
                    "wilcoxon_p_raw": round(w_p, 6),
                    "ttest_stat": round(t_stat, 4),
                    "ttest_p_raw": round(t_p, 6),
                }
            )
        for e, pw, pt in zip(entries, holm_adjust(raw_w), holm_adjust(raw_t)):
            e["wilcoxon_p_holm"] = round(pw, 6)
            e["ttest_p_holm"] = round(pt, 6)
            stat_rows.append(e)

    # Paired Corpus BLEU bootstrap across the 4 primary contrasts
    raw_b: List[float] = []
    b_entries: List[Dict[str, Any]] = []
    for c1, c2 in PRIMARY_CONTRASTS:
        d1 = ds_by_cfg[c1][ds_by_cfg[c1]["eval_included"] == True].set_index("question_id")
        d2 = ds_by_cfg[c2][ds_by_cfg[c2]["eval_included"] == True].set_index("question_id")
        shared_qids = sorted(set(d1.index) & set(d2.index))
        res_b = paired_corpus_bleu_bootstrap(
            references=[str(d1.loc[q, "reference_answer"]) for q in shared_qids],
            hyps_a=[str(d1.loc[q, "generated_answer"]) for q in shared_qids],
            hyps_b=[str(d2.loc[q, "generated_answer"]) for q in shared_qids],
            n_resamples=bleu_resamples,
            seed=seed,
        )
        raw_b.append(res_b["p_value_two_sided"])
        b_entries.append(
            {
                "metric": "corpus_bleu_smoothed",
                "config_a": c1,
                "config_b": c2,
                "n_paired": len(shared_qids),
                "mean_diff_b_minus_a": res_b["diff_b_minus_a"],
                "bootstrap_ci_95_lo": res_b["ci_95_lo"],
                "bootstrap_ci_95_hi": res_b["ci_95_hi"],
                "wilcoxon_stat": None,
                "wilcoxon_p_raw": res_b["p_value_two_sided"],
                "ttest_stat": None,
                "ttest_p_raw": None,
            }
        )
    for e, pb in zip(b_entries, holm_adjust(raw_b)):
        e["wilcoxon_p_holm"] = round(pb, 6)
        e["ttest_p_holm"] = None
        stat_rows.append(e)

    res_csv = out_dir / "COMPARATIVE_RESULTS.csv"
    cat_csv = out_dir / "CATEGORY_COMPARISON.csv"
    stat_csv = out_dir / "PAIRED_STATISTICAL_TESTS.csv"

    pd.DataFrame(overall_rows).to_csv(res_csv, index=False, encoding="utf-8")
    pd.DataFrame(cat_rows).to_csv(cat_csv, index=False, encoding="utf-8")
    pd.DataFrame(stat_rows).to_csv(stat_csv, index=False, encoding="utf-8")

    return {
        "results_csv": str(res_csv),
        "category_csv": str(cat_csv),
        "stats_csv": str(stat_csv),
    }
