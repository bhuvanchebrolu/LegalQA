"""
Prepare the first human-annotation calibration batch (ts2_q_001 through ts2_q_005)
from the full-corpus Test Set 2 master annotation template.

Creates two identical, strictly blinded, unannotated copies:
  - annotator_1_calibration.csv
  - annotator_2_calibration.csv

Does NOT modify the master template, candidate pool, provenance table, or any
existing evaluation scripts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from build_retrieval_candidate_pool import (  # noqa: E402
    ANNOTATION_VALUE_COLUMNS,
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
)

DEFAULT_CALIBRATION_QUESTIONS: List[str] = [
    "ts2_q_001",
    "ts2_q_002",
    "ts2_q_003",
    "ts2_q_004",
    "ts2_q_005",
]


def prepare_calibration_batch(
    master_template_path: Path,
    output_dir: Path,
    question_ids: Sequence[str] = DEFAULT_CALIBRATION_QUESTIONS,
) -> Dict[str, object]:
    if not master_template_path.is_file():
        raise FileNotFoundError(f"Master template not found: {master_template_path}")

    df = pd.read_csv(master_template_path, dtype=str, keep_default_na=False)

    # Verify schema and blinding on master input
    if list(df.columns) != TEMPLATE_COLUMNS:
        raise ValueError(
            f"Unexpected template columns: {list(df.columns)} != {TEMPLATE_COLUMNS}"
        )
    leaked = sorted(set(df.columns) & FORBIDDEN_BLINDED_COLUMNS)
    if leaked:
        raise ValueError(f"Blinding violation in master template: {leaked}")

    q_list = list(question_ids)
    q_set = set(q_list)
    cal_df = df[df["question_id"].isin(q_set)].copy().reset_index(drop=True)

    missing_qs = [q for q in q_list if q not in set(cal_df["question_id"])]
    if missing_qs:
        raise ValueError(f"Missing requested calibration questions: {missing_qs}")

    # Ensure annotation columns are strictly blank
    for col in ANNOTATION_VALUE_COLUMNS:
        cal_df[col] = ""

    output_dir.mkdir(parents=True, exist_ok=True)
    ann1_path = output_dir / "annotator_1_calibration.csv"
    ann2_path = output_dir / "annotator_2_calibration.csv"

    cal_df.to_csv(ann1_path, index=False, encoding="utf-8")
    cal_df.to_csv(ann2_path, index=False, encoding="utf-8")

    counts_per_q = {
        q: int((cal_df["question_id"] == q).sum()) for q in q_list
    }

    return {
        "annotator_1_path": str(ann1_path),
        "annotator_2_path": str(ann2_path),
        "total_candidates": int(len(cal_df)),
        "counts_per_question": counts_per_q,
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    eval_dir = default_repo / "reproduction" / "results" / "full_corpus_evaluation"
    parser = argparse.ArgumentParser(
        description="Prepare independent human-annotation calibration CSVs."
    )
    parser.add_argument(
        "--master-template",
        type=Path,
        default=eval_dir / "human_annotation_template.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=eval_dir / "calibration",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = prepare_calibration_batch(
        master_template_path=args.master_template,
        output_dir=args.output_dir,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
