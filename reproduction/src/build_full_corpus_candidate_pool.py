"""
Dedicated full-corpus Test Set 2 human annotation candidate-pool builder.

Combines full-corpus cosine and MMR top-5 retrieval outputs into a blinded
human annotation pool under `reproduction/results/full_corpus_evaluation/`:
  - retrieval_candidate_pool.csv
  - candidate_provenance.csv
  - human_annotation_template.csv

Reuses `make_candidate_id`, `TEMPLATE_COLUMNS`, `FORBIDDEN_BLINDED_COLUMNS`,
and `has_completed_annotations` from `build_retrieval_candidate_pool.py`.
Never writes to `reproduction/results/retrieval_evaluation/` and refuses to
overwrite existing completed annotations.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import (  # noqa: E402
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
    has_completed_annotations,
    make_candidate_id,
)

REQUIRED_INPUT_COLUMNS = {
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
}

QID_PATTERN = re.compile(r"^ts2_q_(\d{3})$")

EXTRA_FORBIDDEN_BLINDED = FORBIDDEN_BLINDED_COLUMNS | {
    "retrieval_method",
    "distance",
}


def parse_ts2_row_index(question_id: str) -> int:
    m = QID_PATTERN.match(str(question_id).strip())
    if not m:
        raise ValueError(f"Malformed Test Set 2 question_id: '{question_id}' (expected ts2_q_NNN)")
    return int(m.group(1)) - 1


def build_full_corpus_pool(
    cosine_csv: Path,
    mmr_csv: Path,
    test_set_path: Path,
    output_dir: Path,
    top_k: int = 5,
    force_overwrite_template: bool = False,
) -> Dict[str, object]:
    # Guard: never write to pilot retrieval_evaluation directory
    if output_dir.name == "retrieval_evaluation":
        raise ValueError(
            f"Refusing to write full-corpus outputs into pilot directory: {output_dir}"
        )

    for p in (cosine_csv, mmr_csv, test_set_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    template_path = output_dir / "human_annotation_template.csv"
    if has_completed_annotations(template_path) and not force_overwrite_template:
        raise RuntimeError(
            f"Refusing to overwrite completed annotations in {template_path}. "
            "Pass --force-overwrite-template only if you intentionally want to discard them."
        )

    test_df = pd.read_csv(test_set_path)
    for req in ("question", "answer", "type"):
        if req not in test_df.columns:
            raise ValueError(f"Missing required column '{req}' in {test_set_path}")

    input_specs: List[Tuple[str, Path]] = [
        ("cosine", cosine_csv),
        ("mmr", mmr_csv),
    ]

    provenance_rows: List[Dict[str, object]] = []
    candidates: Dict[Tuple[str, str], Dict[str, object]] = {}
    cand_methods: Dict[Tuple[str, str], List[str]] = {}
    raw_counts_by_method: Dict[str, int] = {}
    method_unique_pairs: Dict[str, set[Tuple[str, str]]] = {"cosine": set(), "mmr": set()}

    for expected_method, csv_path in input_specs:
        df = pd.read_csv(csv_path)
        missing_cols = sorted(REQUIRED_INPUT_COLUMNS - set(df.columns))
        if missing_cols:
            raise ValueError(f"Missing required columns {missing_cols} in {csv_path}")

        df = df[df["rank"] <= top_k].copy()
        raw_counts_by_method[expected_method] = len(df)

        for _, row in df.iterrows():
            q_id = str(row["question_id"]).strip()
            orig_idx = parse_ts2_row_index(q_id)
            if orig_idx < 0 or orig_idx >= len(test_df):
                raise ValueError(
                    f"question_id '{q_id}' maps to out-of-range index {orig_idx} in {test_set_path}"
                )

            q_text = str(row["question"]).strip()
            src_row = test_df.iloc[orig_idx]
            if str(src_row["question"]).strip() != q_text:
                raise ValueError(
                    f"Question text mismatch for {q_id} (row {orig_idx}) in {csv_path}"
                )

            ref_answer = str(src_row["answer"]).strip()
            category = str(src_row["type"]).strip()

            method = str(row["retrieval_method"]).strip().lower()
            if method != expected_method:
                raise ValueError(
                    f"Expected retrieval_method='{expected_method}' in {csv_path}, got '{method}'"
                )

            chunk_text = str(row["retrieved_passage"])
            src_filename = str(row["source_filename"])
            doc_id = Path(src_filename).stem
            dist = float(row["distance"])
            cand_id = make_candidate_id(q_id, chunk_text)
            key = (q_id, chunk_text)

            method_unique_pairs[expected_method].add(key)

            provenance_rows.append(
                {
                    "question_id": q_id,
                    "candidate_id": cand_id,
                    "configuration": method,
                    "rank": int(row["rank"]),
                    "cosine_distance": round(dist, 6),
                    "cosine_similarity": round(1.0 - dist, 6),
                    "chunk_id": str(row["chunk_id"]),
                    "document_id": doc_id,
                    "source_filename": src_filename,
                    "document_type": str(row["document_type"]),
                    "chunk_index": int(row["chunk_index"]),
                }
            )

            if key not in candidates:
                candidates[key] = {
                    "question_id": q_id,
                    "orig_row_idx": orig_idx,
                    "question": q_text,
                    "category": category,
                    "reference_answer": ref_answer,
                    "candidate_id": cand_id,
                    "source_filename": src_filename,
                    "document_id": doc_id,
                    "document_type": str(row["document_type"]),
                    "chunk_index": int(row["chunk_index"]),
                    "chunk_text": chunk_text,
                }
                cand_methods[key] = [method]
            else:
                if method not in cand_methods[key]:
                    cand_methods[key].append(method)

    pool_rows: List[Dict[str, object]] = []
    for key, rec in candidates.items():
        methods = sorted(cand_methods[key])
        rec_out = dict(rec)
        rec_out["provenance_configurations"] = "|".join(methods)
        rec_out["provenance_count"] = len(methods)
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

    leaked = set(template_df.columns) & EXTRA_FORBIDDEN_BLINDED
    if leaked:
        raise RuntimeError(f"Blinding violation in template columns: {sorted(leaked)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    pool_path = output_dir / "retrieval_candidate_pool.csv"
    prov_path = output_dir / "candidate_provenance.csv"

    pool_df.to_csv(pool_path, index=False, encoding="utf-8")
    prov_df.to_csv(prov_path, index=False, encoding="utf-8")
    template_df.to_csv(template_path, index=False, encoding="utf-8")

    total_raw = sum(raw_counts_by_method.values())
    total_unique = len(pool_df)
    cross_method_overlap = len(method_unique_pairs["cosine"] & method_unique_pairs["mmr"])
    within_cosine_dups = raw_counts_by_method["cosine"] - len(method_unique_pairs["cosine"])
    within_mmr_dups = raw_counts_by_method["mmr"] - len(method_unique_pairs["mmr"])

    return {
        "pool_path": str(pool_path),
        "provenance_path": str(prov_path),
        "template_path": str(template_path),
        "num_questions": int(pool_df["question_id"].nunique()),
        "raw_counts_by_method": raw_counts_by_method,
        "total_raw_rows": total_raw,
        "total_unique_candidates": total_unique,
        "total_duplicates_collapsed": total_raw - total_unique,
        "cross_method_overlap": cross_method_overlap,
        "within_cosine_exact_duplicates": within_cosine_dups,
        "within_mmr_exact_duplicates": within_mmr_dups,
        "provenance_rows": len(prov_df),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    fc_dir = default_repo / "reproduction" / "results" / "full_corpus"
    parser = argparse.ArgumentParser(
        description="Build full-corpus Test Set 2 blinded human annotation candidate pool."
    )
    parser.add_argument(
        "--cosine-csv",
        type=Path,
        default=fc_dir / "retrieval_cosine_test_set_2_top5.csv",
    )
    parser.add_argument(
        "--mmr-csv",
        type=Path,
        default=fc_dir / "retrieval_mmr_test_set_2_top5.csv",
    )
    parser.add_argument(
        "--test-set-path",
        type=Path,
        default=default_repo / "Test Set 2" / "test_questions_100.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_repo / "reproduction" / "results" / "full_corpus_evaluation",
    )
    parser.add_argument(
        "--force-overwrite-template",
        action="store_true",
        help="Overwrite human_annotation_template.csv even if it contains annotations.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = build_full_corpus_pool(
        cosine_csv=args.cosine_csv,
        mmr_csv=args.mmr_csv,
        test_set_path=args.test_set_path,
        output_dir=args.output_dir,
        force_overwrite_template=args.force_overwrite_template,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
