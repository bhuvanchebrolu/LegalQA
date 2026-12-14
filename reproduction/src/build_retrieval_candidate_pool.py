"""
Build the deduplicated retrieval candidate pool, provenance table, and blinded
human annotation template from existing Task 5 cosine retrieval CSVs.

Reuses existing retrieval CSVs only (no re-embedding, no ChromaDB modification).
Deduplicates ONLY exact passage text (`chunk_text`) within the same `question_id`.
Never overwrites completed annotations in `human_annotation_template.csv`.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd


CONFIG_FILES: List[Tuple[str, str]] = [
    ("original_a", "retrieval_cosine_ailqa_pilot_original_a.csv"),
    ("original_b", "retrieval_cosine_ailqa_pilot_original_b.csv"),
    ("exp_d", "retrieval_cosine_ailqa_pilot_exp_d.csv"),
]

ANNOTATION_VALUE_COLUMNS = [
    "relevance_score",
    "evidence_support",
    "annotator_id",
    "annotation_notes",
]

TEMPLATE_COLUMNS = [
    "question_id",
    "candidate_id",
    "question",
    "reference_answer",
    "source_filename",
    "document_type",
    "chunk_text",
    "relevance_score",
    "evidence_support",
    "annotator_id",
    "annotation_notes",
]

FORBIDDEN_BLINDED_COLUMNS = {
    "configuration",
    "configurations",
    "provenance_configurations",
    "provenance_count",
    "rank",
    "cosine_distance",
    "cosine_similarity",
    "chunk_id",
}


def make_candidate_id(question_id: str, chunk_text: str) -> str:
    """Stable, configuration- and rank-independent candidate ID."""
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:12]
    return f"{question_id}_cand_{digest}"


def has_completed_annotations(template_path: Path) -> bool:
    if not template_path.is_file():
        return False
    existing = pd.read_csv(template_path, dtype=str, keep_default_na=False)
    for col in ANNOTATION_VALUE_COLUMNS:
        if col in existing.columns and existing[col].str.strip().ne("").any():
            return True
    return False


def build_candidate_pool(
    pilot_results_dir: Path,
    test_set_path: Path,
    output_dir: Path,
    top_k: int = 5,
    force_overwrite_template: bool = False,
) -> Dict[str, object]:
    test_df = pd.read_csv(test_set_path)

    provenance_rows: List[Dict[str, object]] = []
    # Map (question_id, exact chunk_text) -> candidate record
    candidates: Dict[Tuple[str, str], Dict[str, object]] = {}
    cand_configs: Dict[Tuple[str, str], List[str]] = {}
    raw_counts_by_config: Dict[str, int] = {}

    for config_name, filename in CONFIG_FILES:
        csv_path = pilot_results_dir / filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing cosine retrieval CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        df = df[df["rank"] <= top_k].copy()
        raw_counts_by_config[config_name] = len(df)

        for _, row in df.iterrows():
            q_id = str(row["question_id"])
            orig_idx = int(row["orig_row_idx"])
            q_text = str(row["question"])
            q_type = str(row["question_type"])
            chunk_text = str(row["chunk_text"])

            # Verify 1-to-1 alignment with Test Set 2 source row
            src_row = test_df.iloc[orig_idx]
            if str(src_row["question"]).strip() != q_text.strip():
                raise ValueError(
                    f"Question mismatch for {q_id} (orig_row_idx={orig_idx}) in {filename}"
                )
            ref_answer = str(src_row["answer"])

            cand_id = make_candidate_id(q_id, chunk_text)
            key = (q_id, chunk_text)

            provenance_rows.append(
                {
                    "question_id": q_id,
                    "candidate_id": cand_id,
                    "configuration": config_name,
                    "rank": int(row["rank"]),
                    "cosine_distance": float(row["cosine_distance"]),
                    "cosine_similarity": float(row["cosine_similarity"]),
                    "chunk_id": str(row["chunk_id"]),
                    "document_id": str(row["document_id"]),
                    "source_filename": str(row["source_filename"]),
                    "document_type": str(row["document_type"]),
                    "chunk_index": int(row["chunk_index"]),
                    "chunk_start": int(row["chunk_start"]),
                    "chunk_end": int(row["chunk_end"]),
                }
            )

            if key not in candidates:
                candidates[key] = {
                    "question_id": q_id,
                    "orig_row_idx": orig_idx,
                    "question": q_text,
                    "category": q_type,
                    "reference_answer": ref_answer,
                    "candidate_id": cand_id,
                    "source_filename": str(row["source_filename"]),
                    "document_id": str(row["document_id"]),
                    "document_type": str(row["document_type"]),
                    "chunk_index": int(row["chunk_index"]),
                    "chunk_start": int(row["chunk_start"]),
                    "chunk_end": int(row["chunk_end"]),
                    "chunk_text": chunk_text,
                }
                cand_configs[key] = [config_name]
            else:
                if config_name not in cand_configs[key]:
                    cand_configs[key].append(config_name)

    # Finalize candidate pool sorted deterministically by (question_id, candidate_id)
    # Sorting by hash-based candidate_id ensures blinded ordering within each question.
    pool_rows: List[Dict[str, object]] = []
    for key, rec in candidates.items():
        cfgs = sorted(cand_configs[key])
        rec_out = dict(rec)
        rec_out["provenance_configurations"] = "|".join(cfgs)
        rec_out["provenance_count"] = len(cfgs)
        pool_rows.append(rec_out)

    pool_df = (
        pd.DataFrame(pool_rows)
        .sort_values(["question_id", "candidate_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    prov_df = (
        pd.DataFrame(provenance_rows)
        .sort_values(["question_id", "configuration", "rank"], kind="mergesort")
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pool_path = output_dir / "retrieval_candidate_pool.csv"
    prov_path = output_dir / "candidate_provenance.csv"
    template_path = output_dir / "human_annotation_template.csv"

    pool_df.to_csv(pool_path, index=False, encoding="utf-8")
    prov_df.to_csv(prov_path, index=False, encoding="utf-8")

    # Build blinded annotation template
    template_df = pd.DataFrame(
        {
            "question_id": pool_df["question_id"],
            "candidate_id": pool_df["candidate_id"],
            "question": pool_df["question"],
            "reference_answer": pool_df["reference_answer"],
            "source_filename": pool_df["source_filename"],
            "document_type": pool_df["document_type"],
            "chunk_text": pool_df["chunk_text"],
            "relevance_score": "",
            "evidence_support": "",
            "annotator_id": "",
            "annotation_notes": "",
        },
        columns=TEMPLATE_COLUMNS,
    )

    # Verify blinding invariant
    assert not (set(template_df.columns) & FORBIDDEN_BLINDED_COLUMNS)

    template_preserved = False
    if has_completed_annotations(template_path) and not force_overwrite_template:
        template_preserved = True
    else:
        template_df.to_csv(template_path, index=False, encoding="utf-8")

    total_raw = sum(raw_counts_by_config.values())
    total_unique = len(pool_df)
    exact_dups_removed = total_raw - total_unique
    per_q_counts = pool_df.groupby("question_id")["candidate_id"].count().to_dict()

    return {
        "pool_path": str(pool_path),
        "provenance_path": str(prov_path),
        "template_path": str(template_path),
        "template_preserved": template_preserved,
        "num_questions": int(pool_df["question_id"].nunique()),
        "raw_counts_by_config": raw_counts_by_config,
        "total_raw_rows": total_raw,
        "total_unique_candidates": total_unique,
        "exact_duplicates_collapsed": exact_dups_removed,
        "provenance_rows": len(prov_df),
        "min_candidates_per_q": int(min(per_q_counts.values())),
        "max_candidates_per_q": int(max(per_q_counts.values())),
        "mean_candidates_per_q": float(sum(per_q_counts.values()) / len(per_q_counts)),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build deduplicated AILQA retrieval candidate pool and blinded annotation template."
    )
    parser.add_argument(
        "--pilot-results-dir",
        type=Path,
        default=default_repo / "reproduction" / "results" / "pilot",
    )
    parser.add_argument(
        "--test-set-path",
        type=Path,
        default=default_repo / "Test Set 2" / "test_questions_100.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_repo / "reproduction" / "results" / "retrieval_evaluation",
    )
    parser.add_argument(
        "--force-overwrite-template",
        action="store_true",
        help="Overwrite human_annotation_template.csv even if it contains annotations.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = build_candidate_pool(
        pilot_results_dir=args.pilot_results_dir,
        test_set_path=args.test_set_path,
        output_dir=args.output_dir,
        force_overwrite_template=args.force_overwrite_template,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
