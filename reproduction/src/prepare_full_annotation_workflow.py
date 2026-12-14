"""
Prepare the full 768-candidate independent human annotation workflow for the
AILQA full-corpus retrieval evaluation (Test Set 2, cosine vs. MMR).

Creates under `reproduction/results/full_corpus_evaluation/full_annotation/`:
  - annotator_1_full.csv
  - annotator_2_full.csv
  - annotation_guidelines.md
  - annotation_manifest.json

Does NOT modify original datasets, pilot artifacts, retrieval CSVs,
candidate pool, provenance table, calibration files, or the master template.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from build_retrieval_candidate_pool import (  # noqa: E402
    ANNOTATION_VALUE_COLUMNS,
    FORBIDDEN_BLINDED_COLUMNS,
    TEMPLATE_COLUMNS,
    has_completed_annotations,
)
from validate_retrieval_annotations import validate_annotations  # noqa: E402

EXTRA_FORBIDDEN_COLUMNS = FORBIDDEN_BLINDED_COLUMNS | {
    "retrieval_method",
    "distance",
}

FINALIZED_GUIDELINES_MD = """# Human Annotation Guidelines — Full-Corpus AILQA Retrieval Evaluation (768 Candidates)

## 1. Scope & Independence
- **Pool**: All 768 unique retrieved candidates across 100 Indian legal questions (`ts2_q_001` through `ts2_q_100`) from AILQA Test Set 2.
- **Files**:
  - Annotator 1: `annotator_1_full.csv` (use a consistent `annotator_id`, e.g., `ann_01`)
  - Annotator 2: `annotator_2_full.csv` (use a consistent `annotator_id`, e.g., `ann_02`)
- **Independence**: Both annotators must score all 768 candidates independently without viewing or discussing each other's labels before reconciliation/adjudication.
- **Blinding**: Files contain no retrieval method (`cosine`/`mmr`), rank, similarity, distance, or provenance information. Candidates within each question are ordered by deterministic hash (`candidate_id`), not rank. Judge every row independently.

---

## 2. Exact Accepted Values (Validator Schema)
Validated by `reproduction/src/validate_retrieval_annotations.py`:

| Column | Required? | Exact Accepted Values |
| :--- | :--- | :--- |
| `relevance_score` | Yes | Integer: `0`, `1`, `2`, or `3` |
| `evidence_support` | Yes | Exact lowercase string: `supports`, `partially supports`, `contradicts`, or `insufficient information` |
| `annotator_id` | Yes | Non-empty string (e.g., `ann_01`, `ann_02`), consistent across all rows |
| `annotation_notes` | Optional | Free text for uncertainty, truncation, or legal discrepancies |

Do **not** modify `question_id`, `candidate_id`, `question`, `reference_answer`, `source_filename`, `document_type`, or `chunk_text`, and do not add, remove, or rename columns.

---

## 3. Relevance Scale (`relevance_score`)
Relevance is judged **against the user's legal question** (how useful the passage is for answering the question under Indian law):

- **`0` — Irrelevant**: Unrelated topic, wrong legal domain, or boilerplate with no bearing on the question.
- **`1` — Weak topical connection with little answer value**: Shares broad keywords or general area of law, but does not meaningfully help answer the specific question.
- **`2` — Useful but incomplete information**: Addresses part of the question, provides useful legal context or a closely related rule, but is incomplete on its own. (Binary relevance threshold: `relevance_score >= 2`.)
- **`3` — Direct and substantive answer to the question**: Directly addresses the core legal issue with applicable statutory provisions, binding judicial principles, or concrete procedural guidance.

---

## 4. Evidence Support (`evidence_support`)
Evidence support is judged **against the legally correct answer** under Indian law (whether the passage supplies verifiable legal grounding):

- **`supports`**: Contains concrete legal authority (statutory text, binding precedent, or clear legal rule) that directly establishes a legally correct answer to the question.
- **`partially supports`**: Provides partial legal basis or supports one aspect of the legally correct answer while leaving other essential elements unaddressed.
- **`contradicts`**: Directly contradicts the legal premise of the question or states a legal rule opposite to the reference answer.
- **`insufficient information`**: Does not provide enough legal substance to support or contradict the legally correct answer (including off-topic passages, vague commentary, or truncated excerpts).

---

## 5. Mandatory Decision Rules
1. **Do not assume the reference answer is legally correct.** Reference answers in Test Set 2 are scraped informal Q&A responses and may contain legal errors or omissions.
2. **Read the question and passage before consulting the reference answer.** Use `reference_answer` only as a secondary orientation aid, never as unquestionable ground truth.
3. **A passage correcting an erroneous premise can be highly relevant and labelled `contradicts`.** If a Supreme Court judgment or statute states accurate Indian law that refutes an erroneous premise in the question or an erroneous `reference_answer`, assign `relevance_score = 3` (or `2` if partial) and `evidence_support = contradicts`, and explain the discrepancy in `annotation_notes`.
4. **Do not automatically give a statutory passage score `3` merely because it quotes a relevant provision.** Score `3` only if the quoted text substantively answers the specific legal question; if it lacks operative provisos, context, or only partially addresses the issue, score `2` (or `1` if merely adjacent).
5. **Distinguish a court's holding from arguments reproduced in a judgment.** Counsel's submissions or lower-court contentions quoted in a judgment are not the court's holding; do not treat reproduced arguments as authoritative support unless the court adopts them.
6. **Do not label distinguishable cases as contradictions.** A judgment reaching a different outcome on different facts or a different statutory provision is not a contradiction—score it `1` (or `0`) with `insufficient information` unless it directly states an opposing legal rule.
7. **Mark incomplete or truncated evidence as `insufficient information` where it cannot establish the legal position.** A chunk that is on-topic (`relevance_score = 2`) but cuts off before stating the holding or operative rule should receive `evidence_support = insufficient information` (note `"truncated"` in `annotation_notes`).
8. **Explain uncertainty in `annotation_notes`.** Flag borderline relevance scores, statutory discrepancies, reproduced arguments vs. holdings, and truncation artifacts.
9. **Adjudication for two-annotator disagreements**: The evaluator aggregates multi-annotator relevance using the unrounded float median (so a `1` vs `2` split yields `1.5 < 2`). Disagreements straddling the relevance threshold (`2`) should be adjudicated before final evaluation.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_full_annotation_workflow(
    master_template_path: Path,
    pool_path: Path,
    provenance_path: Path,
    output_dir: Path,
    force_overwrite: bool = False,
) -> Dict[str, object]:
    for p in (master_template_path, pool_path, provenance_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    # 1. Audit master template against candidate pool
    val_rep = validate_annotations(
        annotation_path=master_template_path,
        pool_path=pool_path,
        allow_incomplete=True,
    )
    if not val_rep.is_valid:
        raise RuntimeError(f"Master template failed validation: {val_rep.errors}")

    master_df = pd.read_csv(master_template_path, dtype=str, keep_default_na=False)
    pool_df = pd.read_csv(pool_path, dtype=str, keep_default_na=False)
    prov_df = pd.read_csv(provenance_path, dtype=str, keep_default_na=False)

    if list(master_df.columns) != TEMPLATE_COLUMNS:
        raise ValueError(f"Unexpected master template columns: {list(master_df.columns)}")
    leaked = sorted(set(master_df.columns) & EXTRA_FORBIDDEN_COLUMNS)
    if leaked:
        raise ValueError(f"Blinding violation in master template: {leaked}")
    if len(master_df) != 768:
        raise ValueError(f"Expected 768 candidates in master template, found {len(master_df)}")
    if master_df["candidate_id"].nunique() != 768:
        raise ValueError("Duplicate candidate_id found in master template")

    for col in ANNOTATION_VALUE_COLUMNS:
        if master_df[col].str.strip().ne("").any():
            raise ValueError(f"Master template column '{col}' is not blank")

    output_dir.mkdir(parents=True, exist_ok=True)
    ann1_path = output_dir / "annotator_1_full.csv"
    ann2_path = output_dir / "annotator_2_full.csv"
    guidelines_path = output_dir / "annotation_guidelines.md"
    manifest_path = output_dir / "annotation_manifest.json"

    for out_csv in (ann1_path, ann2_path):
        if has_completed_annotations(out_csv) and not force_overwrite:
            raise RuntimeError(
                f"Refusing to overwrite completed annotations in {out_csv}. "
                "Pass --force-overwrite only if you intentionally want to discard them."
            )

    # 2. Write two identical, strictly blinded, unannotated copies
    master_df.to_csv(ann1_path, index=False, encoding="utf-8")
    master_df.to_csv(ann2_path, index=False, encoding="utf-8")
    guidelines_path.write_text(FINALIZED_GUIDELINES_MD, encoding="utf-8")

    # 3. Verify outputs and build manifest
    manifest = {
        "workflow": "AILQA Full-Corpus Human Retrieval Evaluation (Test Set 2)",
        "status": "prepared_for_independent_human_annotation",
        "counts": {
            "num_questions": int(master_df["question_id"].nunique()),
            "master_template_rows": int(len(master_df)),
            "unique_candidate_ids": int(master_df["candidate_id"].nunique()),
            "candidate_pool_rows": int(len(pool_df)),
            "provenance_rows": int(len(prov_df)),
            "annotator_1_rows": int(len(master_df)),
            "annotator_2_rows": int(len(master_df)),
        },
        "identity_checks": {
            "annotator_files_identical": sha256_file(ann1_path) == sha256_file(ann2_path),
            "all_candidate_ids_unique": int(master_df["candidate_id"].nunique()) == int(len(master_df)),
            "all_annotation_fields_blank": True,
            "blinding_verified_no_leaked_columns": len(leaked) == 0,
        },
        "schemas": {
            "annotation_columns": TEMPLATE_COLUMNS,
            "annotation_value_columns": ANNOTATION_VALUE_COLUMNS,
            "forbidden_blinded_columns": sorted(EXTRA_FORBIDDEN_COLUMNS),
            "pool_columns": list(pool_df.columns),
            "provenance_columns": list(prov_df.columns),
        },
        "file_hashes_sha256": {
            "human_annotation_template.csv": sha256_file(master_template_path),
            "retrieval_candidate_pool.csv": sha256_file(pool_path),
            "candidate_provenance.csv": sha256_file(provenance_path),
            "annotator_1_full.csv": sha256_file(ann1_path),
            "annotator_2_full.csv": sha256_file(ann2_path),
            "annotation_guidelines.md": sha256_file(guidelines_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )

    return {
        "annotator_1_path": str(ann1_path),
        "annotator_2_path": str(ann2_path),
        "guidelines_path": str(guidelines_path),
        "manifest_path": str(manifest_path),
        "total_candidates": int(len(master_df)),
        "num_questions": int(master_df["question_id"].nunique()),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    eval_dir = default_repo / "reproduction" / "results" / "full_corpus_evaluation"
    parser = argparse.ArgumentParser(
        description="Prepare independent 768-candidate human annotation files and manifest."
    )
    parser.add_argument(
        "--master-template",
        type=Path,
        default=eval_dir / "human_annotation_template.csv",
    )
    parser.add_argument(
        "--pool",
        type=Path,
        default=eval_dir / "retrieval_candidate_pool.csv",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=eval_dir / "candidate_provenance.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=eval_dir / "full_annotation",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Overwrite existing annotator CSVs even if they contain annotations.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = prepare_full_annotation_workflow(
        master_template_path=args.master_template,
        pool_path=args.pool,
        provenance_path=args.provenance,
        output_dir=args.output_dir,
        force_overwrite=args.force_overwrite,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
