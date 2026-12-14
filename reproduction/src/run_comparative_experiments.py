"""
Orchestrator for the AILQA 2x2 Comparative RAG Experiments:
  - E1: cosine_top2 (cosine, top_k=2)
  - E2: cosine_top5 (cosine, top_k=5)
  - E3: mmr_top2    (mmr,    top_k=2)
  - E4: mmr_top5    (mmr,    top_k=5)

Strictly protects the frozen baseline (`qwen2_5_3b_full_test_set_2`),
verifies runtime model digest and prompt content hash against the baseline,
isolates smoke-test outputs from full experiment directories, and reuses
`qa_generation.run_generation_batch` and `evaluate_qa_answers.run_automated_qa_evaluation`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from evaluate_qa_answers import run_automated_qa_evaluation  # noqa: E402
from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    connect_full_corpus_collection,
)
from llm_provider import OllamaProvider  # noqa: E402
from qa_generation import (  # noqa: E402
    compute_prompt_content_hash,
    run_generation_batch,
)
from qa_prompts import get_prompt_template  # noqa: E402

APPROVED_MODEL_NAME = "qwen2.5:3b"
APPROVED_MODEL_DIGEST = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"
APPROVED_PROMPT_NAME = "original_stage2_rag"
APPROVED_PROMPT_VERSION = "1.0"
APPROVED_CHROMA_COUNT = 130085

COMPARATIVE_CONFIGS: List[Dict[str, Any]] = [
    {"id": "E1", "name": "cosine_top2", "retrieval_method": "cosine", "top_k": 2},
    {"id": "E2", "name": "cosine_top5", "retrieval_method": "cosine", "top_k": 5},
    {"id": "E3", "name": "mmr_top2", "retrieval_method": "mmr", "top_k": 2},
    {"id": "E4", "name": "mmr_top5", "retrieval_method": "mmr", "top_k": 5},
]


def get_experiment_output_dir(repo_root: Path, config_name: str, mode: str) -> Path:
    base = repo_root / "reproduction" / "results" / "qa_pipeline" / "comparative"
    if mode == "smoke":
        return base / "smoke_tests" / config_name
    if mode == "full":
        return base / config_name
    raise ValueError(f"Unsupported mode '{mode}'. Choose 'smoke' or 'full'.")


def verify_baseline_integrity(repo_root: Path) -> Dict[str, Any]:
    """Verify all frozen baseline SHA-256 hashes and ChromaDB chunk count."""
    hashes_path = (
        repo_root / "reproduction" / "comparative_experiments" / "baseline_integrity_hashes.json"
    )
    if not hashes_path.is_file():
        raise FileNotFoundError(f"Baseline integrity snapshot not found: {hashes_path}")
    snapshot = json.loads(hashes_path.read_text(encoding="utf-8"))

    mismatches: List[str] = []
    for rel_path, expected_hash in snapshot["baseline_sha256"].items():
        p = repo_root / rel_path
        if not p.is_file():
            mismatches.append(f"MISSING: {rel_path}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected_hash:
            mismatches.append(f"HASH_MISMATCH: {rel_path}")

    db_dir = repo_root / "reproduction" / "vector_db" / "full_corpus" / DEFAULT_COLLECTION_NAME
    _, col = connect_full_corpus_collection(db_dir, DEFAULT_COLLECTION_NAME)
    chroma_count = int(col.count())
    if chroma_count != APPROVED_CHROMA_COUNT:
        mismatches.append(f"CHROMA_COUNT: expected {APPROVED_CHROMA_COUNT}, got {chroma_count}")

    if mismatches:
        raise RuntimeError(f"Baseline integrity verification failed: {mismatches}")

    return {
        "valid": True,
        "verified_files": len(snapshot["baseline_sha256"]),
        "chroma_count": chroma_count,
    }


def verify_runtime_identities(repo_root: Path) -> Dict[str, str]:
    """Verify live Qwen2.5-3B digest and prompt content hash against the frozen baseline."""
    baseline_cfg_path = (
        repo_root
        / "reproduction"
        / "results"
        / "qa_pipeline"
        / "generation"
        / "qwen2_5_3b_full_test_set_2"
        / "checkpoints"
        / "_experiment_config.json"
    )
    baseline_cfg = json.loads(baseline_cfg_path.read_text(encoding="utf-8"))["config"]

    # Prompt hash check
    pt = get_prompt_template(APPROVED_PROMPT_NAME)
    live_prompt_hash = compute_prompt_content_hash(pt.template)
    if pt.version != APPROVED_PROMPT_VERSION or live_prompt_hash != baseline_cfg["prompt_content_hash"]:
        raise RuntimeError(
            f"Prompt hash mismatch: live={live_prompt_hash}, baseline={baseline_cfg['prompt_content_hash']}"
        )

    # Live Ollama model digest check
    prov = OllamaProvider()
    info = prov.check_model_available(APPROVED_MODEL_NAME)
    live_digest = str(info.get("digest", ""))
    if live_digest != APPROVED_MODEL_DIGEST or live_digest != baseline_cfg["model_digest"]:
        raise RuntimeError(
            f"Model digest mismatch: live={live_digest}, approved={APPROVED_MODEL_DIGEST}"
        )

    return {
        "model_name": APPROVED_MODEL_NAME,
        "model_digest": live_digest,
        "prompt_name": pt.name,
        "prompt_version": pt.version,
        "prompt_content_hash": live_prompt_hash,
    }


def run_comparative_suite(
    repo_root: Path,
    mode: str = "smoke",
    config_names: Sequence[str] | None = None,
    run_eval: bool = False,
) -> Dict[str, Any]:
    if mode not in ("smoke", "full"):
        raise ValueError(f"Unsupported mode: {mode}")

    pre_integrity = verify_baseline_integrity(repo_root)
    identities = verify_runtime_identities(repo_root)

    selected = [
        c for c in COMPARATIVE_CONFIGS
        if config_names is None or c["name"] in config_names
    ]
    limit = 5 if mode == "smoke" else None

    results: Dict[str, Any] = {}
    for cfg in selected:
        cname = cfg["name"]
        out_dir = get_experiment_output_dir(repo_root, cname, mode=mode)
        prefix = f"{cname}_{mode}" if mode == "smoke" else cname
        run_label = f"comparative_{mode}_{cname}"

        meta = run_generation_batch(
            repo_root=repo_root,
            dataset_name="test_set_2",
            retrieval_method=cfg["retrieval_method"],
            context_top_k=cfg["top_k"],
            prompt_name=APPROVED_PROMPT_NAME,
            model_name=APPROVED_MODEL_NAME,
            temperature=0.0,
            max_output_tokens=1024,
            limit=limit,
            output_dir=out_dir,
            file_prefix=prefix,
            run_label=run_label,
            resume=True,
        )

        eval_res = None
        if run_eval and mode == "full":
            eval_dir = (
                repo_root
                / "reproduction"
                / "results"
                / "qa_pipeline"
                / "comparative"
                / "evaluation"
                / cname
            )
            eval_res = run_automated_qa_evaluation(
                generated_csv=Path(meta["answers_csv"]),
                reference_csv=repo_root / "Test Set 2" / "test_questions_100.csv",
                provenance_csv=Path(meta["provenance_csv"]),
                output_dir=eval_dir,
                nltk_data_dir=repo_root / "reproduction" / "nltk_data",
                model_cache_dir=repo_root / "reproduction" / "model_cache",
                expected_rows=100,
            )

        results[cname] = {"generation": meta, "evaluation": eval_res}

    post_integrity = verify_baseline_integrity(repo_root)

    summary = {
        "mode": mode,
        "identities": identities,
        "pre_integrity": pre_integrity,
        "post_integrity": post_integrity,
        "configs": results,
    }
    summary_path = (
        repo_root
        / "reproduction"
        / "results"
        / "qa_pipeline"
        / "comparative"
        / ("smoke_tests" if mode == "smoke" else "")
        / f"comparative_{mode}_summary.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AILQA 2x2 comparative RAG experiments.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--configs", nargs="*", default=None)
    parser.add_argument("--run-eval", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo = Path(__file__).resolve().parents[2]
    out = run_comparative_suite(
        repo_root=repo,
        mode=args.mode,
        config_names=args.configs,
        run_eval=args.run_eval,
    )
    print("COMPARATIVE_SUITE_DONE mode:", out["mode"], "post_integrity:", out["post_integrity"])
