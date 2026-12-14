"""
Automated answer-quality evaluation pipeline for AILQA Test Set 2 local-model
QA generation (`qwen2.5:3b`, MMR top-2, `original_stage2_rag` v1.0).

Computes:
  - ROUGE-1, ROUGE-2, ROUGE-L F1 (`rouge-score`, `use_stemmer=True`)
  - Primary Corpus BLEU (`nltk.translate.bleu_score.corpus_bleu`, `SmoothingFunction().method1`)
    + per-question `sentence_bleu_smoothed`
  - Corrected METEOR (`nltk.translate.meteor_score.meteor_score([reference_tokens], hypothesis_tokens)`)
    correcting the swapped-argument bug in `Codes/metric.ipynb`
  - Semantic cosine similarity (`sentence-transformers/all-mpnet-base-v2`, CPU float32)

Strictly excludes GPT-4 and human expert ratings, and never assigns artificial
zero scores to incomplete answers (e.g., `ts2_q_066`, `done_reason == "length"`).
Automated text metrics do NOT establish legal correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import nltk
import numpy as np
import pandas as pd
import torch
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

MPNET_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def configure_nltk_data(nltk_data_dir: Path) -> None:
    nd_str = str(nltk_data_dir.resolve())
    if nd_str not in nltk.data.path:
        nltk.data.path.insert(0, nd_str)


def tokenize_text(text: str) -> List[str]:
    """Consistent lowercase NLTK word tokenization for BLEU and METEOR."""
    return [tok.lower() for tok in word_tokenize(str(text))]


def build_evaluation_dataset(
    generated_csv: Path,
    reference_csv: Path,
    provenance_csv: Path,
    expected_rows: int = 100,
) -> pd.DataFrame:
    """
    Deterministically join generated answers with Test Set 2 reference answers
    by `question_id` and verify exact question-text agreement.
    """
    gen_df = pd.read_csv(generated_csv, dtype=str, keep_default_na=False)
    ref_df = pd.read_csv(reference_csv, dtype=str, keep_default_na=False)
    prov_df = pd.read_csv(provenance_csv, dtype=str, keep_default_na=False)

    if gen_df["question_id"].duplicated().any():
        raise ValueError("Duplicate question_id found in generated answers CSV.")
    if len(gen_df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} generated rows, found {len(gen_df)}.")
    if len(ref_df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} reference rows, found {len(ref_df)}.")

    ref_df = ref_df.copy()
    ref_df["question_id"] = [f"ts2_q_{i + 1:03d}" for i in range(len(ref_df))]
    if ref_df["answer"].str.strip().eq("").any():
        raise ValueError("One or more reference answers are empty.")

    # Aggregate provenance per question_id
    prov_grouped = (
        prov_df.sort_values(["question_id", "rank"])
        .groupby("question_id")
        .agg(
            provenance_chunk_ids=("chunk_id", lambda s: "|".join(s.tolist())),
            provenance_sources=("source_filename", lambda s: "|".join(s.tolist())),
            provenance_count=("chunk_id", "count"),
        )
        .reset_index()
    )

    merged = gen_df.merge(
        ref_df[["question_id", "question", "answer", "type"]],
        on="question_id",
        how="inner",
        suffixes=("_gen", "_ref"),
    )
    if len(merged) != expected_rows:
        raise ValueError(f"ID join produced {len(merged)} rows; expected {expected_rows}.")

    # Verify exact question-text agreement (never rely merely on row position)
    mismatches = merged[
        merged["question_gen"].str.strip() != merged["question_ref"].str.strip()
    ]
    if len(mismatches) > 0:
        bad_qids = mismatches["question_id"].tolist()[:5]
        raise ValueError(f"Question-text mismatch after ID join for: {bad_qids}")

    merged = merged.merge(prov_grouped, on="question_id", how="left")

    eval_included = (
        (merged["generation_status"].str.strip() == "ok")
        & (merged["done_reason"].str.strip().str.lower() == "stop")
        & (merged["answer_gen"].str.strip() != "")
    )

    out_df = pd.DataFrame(
        {
            "question_id": merged["question_id"],
            "question": merged["question_ref"].str.strip(),
            "category": merged["type"].str.strip(),
            "generated_answer": merged["answer_gen"],
            "reference_answer": merged["answer_ref"].str.strip(),
            "generation_status": merged["generation_status"].str.strip(),
            "done_reason": merged["done_reason"].str.strip(),
            "eval_included": eval_included,
            "retrieval_method": merged["retrieval_method"].str.strip(),
            "context_top_k": merged["context_top_k"].astype(int),
            "provenance_count": merged["provenance_count"].fillna(0).astype(int),
            "provenance_chunk_ids": merged["provenance_chunk_ids"].fillna(""),
            "provenance_sources": merged["provenance_sources"].fillna(""),
        }
    )
    return out_df


def compute_lexical_scores(
    generated_answer: str,
    reference_answer: str,
    scorer: rouge_scorer.RougeScorer,
    smoother: Callable[..., Any],
) -> Dict[str, float]:
    """Compute ROUGE-1/2/L F1, smoothed sentence BLEU, and corrected METEOR."""
    # rouge_scorer.score(target=reference, prediction=generated)
    r_scores = scorer.score(reference_answer, generated_answer)
    ref_toks = tokenize_text(reference_answer)
    hyp_toks = tokenize_text(generated_answer)

    s_bleu = float(
        sentence_bleu([ref_toks], hyp_toks, smoothing_function=smoother)
    )
    # Corrected argument order: meteor_score([reference_tokens], hypothesis_tokens)
    m_score = float(meteor_score([ref_toks], hyp_toks))

    return {
        "rouge_1_f1": round(float(r_scores["rouge1"].fmeasure), 6),
        "rouge_2_f1": round(float(r_scores["rouge2"].fmeasure), 6),
        "rouge_l_f1": round(float(r_scores["rougeL"].fmeasure), 6),
        "sentence_bleu_smoothed": round(s_bleu, 6),
        "meteor_corrected": round(m_score, 6),
    }


def compute_corpus_bleu(
    references: Sequence[str],
    hypotheses: Sequence[str],
    smoother: Callable[..., Any],
) -> float:
    if not references:
        return float("nan")
    list_of_refs = [[tokenize_text(r)] for r in references]
    hyps = [tokenize_text(h) for h in hypotheses]
    return float(corpus_bleu(list_of_refs, hyps, smoothing_function=smoother))


def compute_semantic_cosine_similarities(
    generated_texts: Sequence[str],
    reference_texts: Sequence[str],
    encoder: Any,
    batch_size: int = 16,
) -> np.ndarray:
    """Encode generated and reference texts with the same model and compute row-wise cosine similarity."""
    if len(generated_texts) == 0:
        return np.array([], dtype=np.float64)
    with torch.inference_mode():
        gen_embs = np.asarray(
            encoder.encode(
                list(generated_texts),
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
                convert_to_numpy=True,
            ),
            dtype=np.float64,
        )
        ref_embs = np.asarray(
            encoder.encode(
                list(reference_texts),
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
                convert_to_numpy=True,
            ),
            dtype=np.float64,
        )
    gen_norms = np.linalg.norm(gen_embs, axis=1)
    ref_norms = np.linalg.norm(ref_embs, axis=1)
    denom = np.where((gen_norms * ref_norms) == 0.0, 1.0, gen_norms * ref_norms)
    return np.sum(gen_embs * ref_embs, axis=1) / denom


def run_automated_qa_evaluation(
    generated_csv: Path,
    reference_csv: Path,
    provenance_csv: Path,
    output_dir: Path,
    nltk_data_dir: Path,
    model_cache_dir: Path,
    expected_rows: int = 100,
    encoder_override: Any = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    configure_nltk_data(nltk_data_dir)

    eval_df = build_evaluation_dataset(
        generated_csv=generated_csv,
        reference_csv=reference_csv,
        provenance_csv=provenance_csv,
        expected_rows=expected_rows,
    )

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smoother = SmoothingFunction().method1

    if encoder_override is not None:
        encoder = encoder_override
        mpnet_revision = "mock_encoder"
    else:
        os.environ["HF_HOME"] = str(model_cache_dir.resolve())
        encoder = SentenceTransformer(
            MPNET_MODEL_NAME,
            cache_folder=str(model_cache_dir.resolve()),
            device="cpu",
            model_kwargs={"dtype": torch.float32},
        )
        # Resolve local snapshot revision if present
        mpnet_revision = "unknown"
        snaps_dir = model_cache_dir / "models--sentence-transformers--all-mpnet-base-v2" / "snapshots"
        if snaps_dir.is_dir():
            snaps = sorted(p.name for p in snaps_dir.iterdir() if p.is_dir())
            if snaps:
                mpnet_revision = snaps[0]

    included_mask = eval_df["eval_included"].to_numpy(dtype=bool)
    included_df = eval_df[included_mask].reset_index(drop=True)
    excluded_df = eval_df[~included_mask].reset_index(drop=True)

    # Compute semantic similarities on included rows only (never score excluded rows as 0)
    sem_sims = compute_semantic_cosine_similarities(
        included_df["generated_answer"].tolist(),
        included_df["reference_answer"].tolist(),
        encoder=encoder,
    )
    sem_by_qid = {
        str(qid): round(float(sim), 6)
        for qid, sim in zip(included_df["question_id"], sem_sims)
    }

    per_q_rows: List[Dict[str, Any]] = []
    for _, row in eval_df.iterrows():
        qid = str(row["question_id"])
        inc = bool(row["eval_included"])
        if inc:
            lex = compute_lexical_scores(
                str(row["generated_answer"]),
                str(row["reference_answer"]),
                scorer=scorer,
                smoother=smoother,
            )
            sem_val: Optional[float] = sem_by_qid[qid]
        else:
            lex = {
                "rouge_1_f1": None,
                "rouge_2_f1": None,
                "rouge_l_f1": None,
                "sentence_bleu_smoothed": None,
                "meteor_corrected": None,
            }
            sem_val = None

        per_q_rows.append(
            {
                "question_id": qid,
                "category": row["category"],
                "eval_included": inc,
                "generation_status": row["generation_status"],
                "done_reason": row["done_reason"],
                "rouge_1_f1": lex["rouge_1_f1"],
                "rouge_2_f1": lex["rouge_2_f1"],
                "rouge_l_f1": lex["rouge_l_f1"],
                "sentence_bleu_smoothed": lex["sentence_bleu_smoothed"],
                "meteor_corrected": lex["meteor_corrected"],
                "mpnet_cosine_similarity": sem_val,
            }
        )

    per_q_df = pd.DataFrame(per_q_rows)
    valid_pq = per_q_df[per_q_df["eval_included"]].copy()

    metric_cols = [
        "rouge_1_f1",
        "rouge_2_f1",
        "rouge_l_f1",
        "sentence_bleu_smoothed",
        "meteor_corrected",
        "mpnet_cosine_similarity",
    ]

    overall_corpus_bleu = round(
        compute_corpus_bleu(
            included_df["reference_answer"].tolist(),
            included_df["generated_answer"].tolist(),
            smoother=smoother,
        ),
        6,
    )

    overall_metrics: Dict[str, Any] = {
        "valid_n": int(len(valid_pq)),
        "total_n": int(len(per_q_df)),
        "excluded_n": int(len(excluded_df)),
        "excluded_question_ids": excluded_df["question_id"].tolist(),
        "corpus_bleu_smoothed": overall_corpus_bleu,
    }
    for col in metric_cols:
        overall_metrics[f"{col}_mean"] = round(float(valid_pq[col].mean()), 6)
        overall_metrics[f"{col}_std"] = round(float(valid_pq[col].std()), 6)

    # Category-level aggregation
    cat_rows: List[Dict[str, Any]] = []
    for cat in sorted(eval_df["category"].unique().tolist()):
        c_inc = included_df[included_df["category"] == cat]
        c_pq = valid_pq[valid_pq["category"] == cat]
        c_row: Dict[str, Any] = {
            "category": cat,
            "valid_n": int(len(c_pq)),
            "total_n": int((eval_df["category"] == cat).sum()),
            "corpus_bleu_smoothed": round(
                compute_corpus_bleu(
                    c_inc["reference_answer"].tolist(),
                    c_inc["generated_answer"].tolist(),
                    smoother=smoother,
                ),
                6,
            ),
        }
        for col in metric_cols:
            c_row[f"{col}_mean"] = round(float(c_pq[col].mean()), 6)
            c_row[f"{col}_std"] = round(float(c_pq[col].std()), 6)
        cat_rows.append(c_row)
    cat_df = pd.DataFrame(cat_rows)

    elapsed = round(time.perf_counter() - t0, 3)

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_ds_path = output_dir / "evaluation_dataset.csv"
    per_q_path = output_dir / "per_question_metrics.csv"
    overall_path = output_dir / "overall_metrics.json"
    cat_path = output_dir / "category_metrics.csv"
    meta_path = output_dir / "evaluation_metadata.json"
    report_path = output_dir / "evaluation_report.md"

    eval_df.to_csv(eval_ds_path, index=False, encoding="utf-8")
    per_q_df.to_csv(per_q_path, index=False, encoding="utf-8")
    overall_path.write_text(
        json.dumps(overall_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    cat_df.to_csv(cat_path, index=False, encoding="utf-8")

    pkg_versions = {}
    for pkg in ("rouge-score", "nltk", "sentence-transformers", "torch", "numpy", "pandas"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    metadata = {
        "experiment_classification": "Local-model reproduction variant automated text evaluation (qwen2.5:3b, MMR top-2, original_stage2_rag v1.0)",
        "disclaimer": "Automated lexical and semantic similarity metrics measure surface/embedding overlap with scraped Test Set 2 reference answers and do NOT establish legal correctness.",
        "inputs": {
            "generated_csv": str(generated_csv),
            "generated_csv_sha256": sha256_file(generated_csv),
            "reference_csv": str(reference_csv),
            "reference_csv_sha256": sha256_file(reference_csv),
            "provenance_csv": str(provenance_csv),
            "provenance_csv_sha256": sha256_file(provenance_csv),
        },
        "join_validation": {
            "total_rows": int(len(eval_df)),
            "valid_n": int(len(valid_pq)),
            "excluded_n": int(len(excluded_df)),
            "excluded_questions": [
                {
                    "question_id": str(r["question_id"]),
                    "category": str(r["category"]),
                    "done_reason": str(r["done_reason"]),
                    "reason": "Incomplete generation (hit max_output_tokens limit); excluded rather than scored as 0.",
                }
                for _, r in excluded_df.iterrows()
            ],
        },
        "metric_configuration": {
            "rouge": "rouge-score RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True); F1",
            "bleu": "NLTK corpus_bleu (primary) & sentence_bleu (secondary) with SmoothingFunction().method1 and lowercase word_tokenize",
            "meteor": "NLTK meteor_score([reference_tokens], hypothesis_tokens) — corrects swapped-argument bug in original Codes/metric.ipynb",
            "semantic_similarity": f"{MPNET_MODEL_NAME} (revision={mpnet_revision}, CPU float32, cosine similarity)",
        },
        "package_versions": pkg_versions,
        "hardware": {
            "platform": platform.platform(),
            "device": "cpu",
        },
        "elapsed_sec": elapsed,
        "outputs": {
            "evaluation_dataset": str(eval_ds_path),
            "per_question_metrics": str(per_q_path),
            "overall_metrics": str(overall_path),
            "category_metrics": str(cat_path),
            "evaluation_report": str(report_path),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    # Render Markdown report
    lines = [
        "# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)",
        "",
        "> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.",
        "",
        "## 1. Evaluation Scope & Denominators",
        f"- **Valid evaluated answers**: `{overall_metrics['valid_n']} / {overall_metrics['total_n']}`",
        f"- **Excluded incomplete questions**: `{overall_metrics['excluded_question_ids']}` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).",
        f"- **Semantic model**: `{MPNET_MODEL_NAME}` (revision: `{mpnet_revision}`, CPU `float32`).",
        f"- **Elapsed time**: `{elapsed}s`.",
        "",
        "## 2. Overall Metrics (`n = 99`)",
        "| Metric | Value (Mean ± Std) |",
        "| :--- | ---: |",
        f"| **ROUGE-1 F1** | {overall_metrics['rouge_1_f1_mean']:.4f} ± {overall_metrics['rouge_1_f1_std']:.4f} |",
        f"| **ROUGE-2 F1** | {overall_metrics['rouge_2_f1_mean']:.4f} ± {overall_metrics['rouge_2_f1_std']:.4f} |",
        f"| **ROUGE-L F1** | {overall_metrics['rouge_l_f1_mean']:.4f} ± {overall_metrics['rouge_l_f1_std']:.4f} |",
        f"| **Corpus BLEU (smoothed, primary)** | {overall_metrics['corpus_bleu_smoothed']:.4f} |",
        f"| Sentence BLEU (smoothed, secondary) | {overall_metrics['sentence_bleu_smoothed_mean']:.4f} ± {overall_metrics['sentence_bleu_smoothed_std']:.4f} |",
        f"| **METEOR (corrected order)** | {overall_metrics['meteor_corrected_mean']:.4f} ± {overall_metrics['meteor_corrected_std']:.4f} |",
        f"| **MPNet Cosine Similarity** | {overall_metrics['mpnet_cosine_similarity_mean']:.4f} ± {overall_metrics['mpnet_cosine_similarity_std']:.4f} |",
        "",
        "## 3. Category-Level Metrics",
        "| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, cr in cat_df.iterrows():
        lines.append(
            f"| {cr['category']} | {int(cr['valid_n'])}/{int(cr['total_n'])} | "
            f"{cr['rouge_1_f1_mean']:.4f} | {cr['rouge_2_f1_mean']:.4f} | {cr['rouge_l_f1_mean']:.4f} | "
            f"{cr['corpus_bleu_smoothed']:.4f} | {cr['meteor_corrected_mean']:.4f} | {cr['mpnet_cosine_similarity_mean']:.4f} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "overall_metrics": overall_metrics,
        "category_metrics": cat_rows,
        "metadata_path": str(meta_path),
        "report_path": str(report_path),
    }


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    gen_dir = repo / "reproduction" / "results" / "qa_pipeline" / "generation" / "qwen2_5_3b_full_test_set_2"
    parser = argparse.ArgumentParser(description="Run automated QA answer evaluation.")
    parser.add_argument("--generated-csv", type=Path, default=gen_dir / "qwen2_5_3b_full_test_set_2.csv")
    parser.add_argument("--reference-csv", type=Path, default=repo / "Test Set 2" / "test_questions_100.csv")
    parser.add_argument("--provenance-csv", type=Path, default=gen_dir / "qwen2_5_3b_full_test_set_2_provenance.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "reproduction" / "results" / "qa_pipeline" / "evaluation" / "automated",
    )
    parser.add_argument("--nltk-data-dir", type=Path, default=repo / "reproduction" / "nltk_data")
    parser.add_argument("--model-cache-dir", type=Path, default=repo / "reproduction" / "model_cache")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = run_automated_qa_evaluation(
        generated_csv=args.generated_csv,
        reference_csv=args.reference_csv,
        provenance_csv=args.provenance_csv,
        output_dir=args.output_dir,
        nltk_data_dir=args.nltk_data_dir,
        model_cache_dir=args.model_cache_dir,
    )
    print(json.dumps(res["overall_metrics"], indent=2))
