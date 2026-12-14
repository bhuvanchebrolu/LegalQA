"""
Validate blinded human retrieval annotation CSVs against the Task 6 candidate pool.

Checks:
  - Required columns and absence of leaked unblinded fields (configuration/rank/distance).
  - Exact candidate coverage against retrieval_candidate_pool.csv.
  - Domain validity of relevance_score ({0, 1, 2, 3}) and evidence_support
    ({"supports", "partially supports", "contradicts", "insufficient information"}).
  - Non-empty annotator_id and absence of duplicate (question_id, candidate_id, annotator_id).
  - Completeness (strict by default; --allow-incomplete for in-progress checks).
  - Non-fatal logical consistency warnings (e.g., relevance=0 with evidence='supports').
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set, Tuple

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from build_retrieval_candidate_pool import (  # noqa: E402
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
)

VALID_RELEVANCE_SCORES: Set[int] = {0, 1, 2, 3}
VALID_EVIDENCE_LABELS: Set[str] = {
    "supports",
    "partially supports",
    "contradicts",
    "insufficient information",
}


@dataclass
class ValidationReport:
    is_valid: bool
    total_rows: int
    completed_rows: int
    incomplete_rows: int
    annotators: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_annotations(
    annotation_path: Path,
    pool_path: Path,
    allow_incomplete: bool = False,
) -> ValidationReport:
    errors: List[str] = []
    warnings: List[str] = []

    if not annotation_path.is_file():
        return ValidationReport(
            is_valid=False,
            total_rows=0,
            completed_rows=0,
            incomplete_rows=0,
            errors=[f"Annotation file not found: {annotation_path}"],
        )
    if not pool_path.is_file():
        return ValidationReport(
            is_valid=False,
            total_rows=0,
            completed_rows=0,
            incomplete_rows=0,
            errors=[f"Candidate pool file not found: {pool_path}"],
        )

    ann_df = pd.read_csv(annotation_path, dtype=str, keep_default_na=False)
    pool_df = pd.read_csv(pool_path, dtype=str, keep_default_na=False)

    # 1. Column & blinding checks
    missing_cols = [c for c in TEMPLATE_COLUMNS if c not in ann_df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    leaked_cols = sorted(set(ann_df.columns) & FORBIDDEN_BLINDED_COLUMNS)
    if leaked_cols:
        errors.append(f"Blinding violation — forbidden columns present: {leaked_cols}")

    if missing_cols:
        return ValidationReport(
            is_valid=False,
            total_rows=len(ann_df),
            completed_rows=0,
            incomplete_rows=len(ann_df),
            errors=errors,
            warnings=warnings,
        )

    # 2. Candidate ID coverage & duplicate checks
    expected_pairs: Set[Tuple[str, str]] = set(
        zip(pool_df["question_id"], pool_df["candidate_id"])
    )
    observed_pairs: Set[Tuple[str, str]] = set(
        zip(ann_df["question_id"], ann_df["candidate_id"])
    )

    unknown_pairs = sorted(observed_pairs - expected_pairs)
    if unknown_pairs:
        errors.append(
            f"Found {len(unknown_pairs)} unknown (question_id, candidate_id) pairs "
            f"(e.g. {unknown_pairs[:3]})"
        )

    missing_pairs = sorted(expected_pairs - observed_pairs)
    if missing_pairs:
        errors.append(
            f"Missing {len(missing_pairs)} candidate pool pairs from annotation file "
            f"(e.g. {missing_pairs[:3]})"
        )

    dup_mask = ann_df.duplicated(
        subset=["question_id", "candidate_id", "annotator_id"], keep=False
    )
    if dup_mask.any():
        dup_count = int(dup_mask.sum())
        errors.append(
            f"Found {dup_count} duplicate (question_id, candidate_id, annotator_id) rows"
        )

    # 3. Row-level value & completeness validation
    completed = 0
    incomplete = 0
    annotators_seen: Set[str] = set()

    for idx, row in ann_df.iterrows():
        rel_raw = row["relevance_score"].strip()
        ev_raw = row["evidence_support"].strip().lower()
        ann_id = row["annotator_id"].strip()

        if ann_id:
            annotators_seen.add(ann_id)

        row_incomplete = (rel_raw == "") or (ev_raw == "") or (ann_id == "")
        if row_incomplete:
            incomplete += 1
            if not allow_incomplete:
                if len(errors) < 25:
                    errors.append(
                        f"Row {idx} ({row['candidate_id']}): incomplete annotation "
                        f"(relevance_score='{rel_raw}', evidence_support='{ev_raw}', annotator_id='{ann_id}')"
                    )
            continue

        completed += 1

        # Validate relevance_score
        try:
            rel_val = int(rel_raw)
        except ValueError:
            errors.append(
                f"Row {idx} ({row['candidate_id']}): non-integer relevance_score '{rel_raw}'"
            )
            rel_val = -1

        if rel_val not in VALID_RELEVANCE_SCORES:
            errors.append(
                f"Row {idx} ({row['candidate_id']}): relevance_score {rel_val} not in {{0,1,2,3}}"
            )

        # Validate evidence_support
        if ev_raw not in VALID_EVIDENCE_LABELS:
            errors.append(
                f"Row {idx} ({row['candidate_id']}): invalid evidence_support '{ev_raw}'"
            )

        # Non-fatal logical consistency warnings
        if rel_val == 0 and ev_raw in {"supports", "partially supports"}:
            warnings.append(
                f"Row {idx} ({row['candidate_id']}): relevance_score=0 paired with evidence_support='{ev_raw}'"
            )
        if rel_val == 3 and ev_raw == "insufficient information":
            warnings.append(
                f"Row {idx} ({row['candidate_id']}): relevance_score=3 paired with evidence_support='insufficient information'"
            )

    if incomplete > 0 and not allow_incomplete and len(errors) >= 25:
        errors.append(f"... total incomplete rows: {incomplete}")

    return ValidationReport(
        is_valid=(len(errors) == 0),
        total_rows=len(ann_df),
        completed_rows=completed,
        incomplete_rows=incomplete,
        annotators=sorted(annotators_seen),
        errors=errors,
        warnings=warnings,
    )


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    eval_dir = default_repo / "reproduction" / "results" / "retrieval_evaluation"
    parser = argparse.ArgumentParser(
        description="Validate human retrieval annotations against the Task 6 candidate pool."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=eval_dir / "human_annotation_template.csv",
        help="Path to the annotation CSV to validate.",
    )
    parser.add_argument(
        "--pool",
        type=Path,
        default=eval_dir / "retrieval_candidate_pool.csv",
        help="Path to retrieval_candidate_pool.csv.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow blank annotation cells (useful for verifying an unfilled template).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    rep = validate_annotations(
        annotation_path=args.annotations,
        pool_path=args.pool,
        allow_incomplete=args.allow_incomplete,
    )
    print(f"valid: {rep.is_valid}")
    print(f"total_rows: {rep.total_rows}")
    print(f"completed_rows: {rep.completed_rows}")
    print(f"incomplete_rows: {rep.incomplete_rows}")
    print(f"annotators: {rep.annotators}")
    if rep.warnings:
        print(f"warnings ({len(rep.warnings)}):")
        for w in rep.warnings[:10]:
            print(f"  - {w}")
    if rep.errors:
        print(f"errors ({len(rep.errors)}):")
        for e in rep.errors[:25]:
            print(f"  - {e}")
        sys.exit(1)
