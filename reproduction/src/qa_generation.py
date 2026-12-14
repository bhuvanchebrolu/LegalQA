"""
Modular local QA generation pipeline connecting `QAContextBuilder`,
`qa_prompts.py`, and `llm_provider.py` (Ollama), with atomic per-question
checkpointing and safe resume support.

Planned final model configuration:
  - model_name        : qwen3:4b
  - temperature       : 0.0
  - max_output_tokens : 1024
  - retrieval_method  : mmr
  - context_top_k     : 2
  - prompt_name       : original_stage2_rag

Never modifies the ChromaDB index, original repository files, or datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    PINNED_MODEL_REVISION,
    get_or_compute_query_embeddings,
    load_benchmark_dataset,
)
from llm_provider import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_PLANNED_MODEL,
    DEFAULT_TEMPERATURE,
    GenerationConfig,
    LLMProvider,
    LLMProviderError,
    OllamaProvider,
)
from qa_context_builder import (  # noqa: E402
    PROVENANCE_EXPORT_COLUMNS,
    QAContextBuilder,
    VALID_CONTEXT_TOP_K,
    VALID_RETRIEVAL_METHODS,
)
from qa_prompts import get_prompt_template, list_prompts  # noqa: E402


ANSWER_EXPORT_COLUMNS = [
    "question_id",
    "question",
    "answer",
    "retrieval_method",
    "context_top_k",
    "prompt_name",
    "prompt_version",
    "model_name",
    "model_digest",
    "temperature",
    "max_output_tokens",
    "generation_status",
    "done_reason",
    "prompt_eval_count",
    "eval_count",
    "answer_char_count",
    "generation_time_seconds",
    "error_message",
]


class CheckpointConfigMismatchError(ValueError):
    """Raised when existing checkpoints do not match the requested run configuration."""


def compute_prompt_content_hash(prompt_template_text: str) -> str:
    if not isinstance(prompt_template_text, str) or not prompt_template_text.strip():
        raise ValueError("Cannot compute prompt_content_hash: prompt template is empty.")
    return hashlib.sha256(prompt_template_text.encode("utf-8")).hexdigest()


def compute_dataset_content_hash(questions_df: pd.DataFrame) -> str:
    if questions_df is None or len(questions_df) == 0:
        raise ValueError("Cannot compute dataset_content_hash: questions_df is empty.")
    h = hashlib.sha256()
    for _, row in questions_df.iterrows():
        qid = str(row["question_id"]).strip()
        qtxt = str(row["question"]).strip()
        if not qid or not qtxt:
            raise ValueError("Cannot compute dataset_content_hash: blank question_id or question.")
        h.update(f"{qid}\t{qtxt}\n".encode("utf-8"))
    return h.hexdigest()


def compute_retrieval_index_identity(collection: Any, collection_name: str) -> str:
    if not str(collection_name).strip():
        raise ValueError("Cannot compute retrieval_index_identity: collection_name is empty.")
    count = int(collection.count())
    if count <= 0:
        raise ValueError("Cannot compute retrieval_index_identity: collection is empty.")
    raw_meta = getattr(collection, "metadata", None)
    meta_dict = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    payload = {
        "collection_name": str(collection_name),
        "count": count,
        "metadata": meta_dict,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_config_fingerprint(
    dataset_name: str,
    dataset_content_hash: str,
    retrieval_method: str,
    context_top_k: int,
    retrieval_index_identity: str,
    embedding_model_revision: str,
    prompt_name: str,
    prompt_version: str,
    prompt_content_hash: str,
    provider: str,
    model_name: str,
    model_digest: str,
    temperature: float,
    max_output_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    """Return a deterministic SHA-256 fingerprint (v2.0) and canonical config dict."""
    required_str_fields = {
        "dataset": dataset_name,
        "dataset_content_hash": dataset_content_hash,
        "retrieval_method": retrieval_method,
        "retrieval_index_identity": retrieval_index_identity,
        "embedding_model_revision": embedding_model_revision,
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
        "prompt_content_hash": prompt_content_hash,
        "provider": provider,
        "model_name": model_name,
        "model_digest": model_digest,
    }
    for k, v in required_str_fields.items():
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"Missing or empty required fingerprint identity field: '{k}'")

    cfg_dict = {
        "schema_version": "2.0",
        "dataset": str(dataset_name),
        "dataset_content_hash": str(dataset_content_hash),
        "retrieval_method": str(retrieval_method),
        "context_top_k": int(context_top_k),
        "retrieval_index_identity": str(retrieval_index_identity),
        "embedding_model_revision": str(embedding_model_revision),
        "prompt_name": str(prompt_name),
        "prompt_version": str(prompt_version),
        "prompt_content_hash": str(prompt_content_hash),
        "provider": str(provider),
        "model_name": str(model_name),
        "model_digest": str(model_digest),
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
    }
    canonical = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, cfg_dict


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    with tmp_path.open("wb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def is_record_complete_success(
    rec: Dict[str, Any],
    expected_top_k: Optional[int] = None,
    expected_question_id: Optional[str] = None,
    expected_retrieval_method: Optional[str] = None,
) -> bool:
    """
    Return True ONLY if a generation record is naturally completed (`done_reason == 'stop'`),
    non-empty, and has valid, consistent provenance matching the expected top-k and question_id.
    """
    if rec.get("generation_status") != "ok":
        return False
    ans = rec.get("answer")
    if not isinstance(ans, str) or not ans.strip():
        return False
    done_reason = str(rec.get("done_reason") or "").strip().lower()
    if done_reason != "stop":
        return False

    req_top_k = expected_top_k if expected_top_k is not None else int(rec.get("context_top_k", 0))
    if req_top_k <= 0:
        return False
    if expected_retrieval_method is not None and str(rec.get("retrieval_method", "")) != expected_retrieval_method:
        return False
    if int(rec.get("context_top_k", -1)) != req_top_k:
        return False

    prov = rec.get("provenance")
    if not isinstance(prov, list) or len(prov) != req_top_k:
        return False

    qid = expected_question_id if expected_question_id is not None else str(rec.get("question_id", ""))
    for p in prov:
        if not isinstance(p, dict):
            return False
        if not str(p.get("chunk_id", "")).strip() or not str(p.get("source_filename", "")).strip():
            return False
        if "question_id" in p and str(p["question_id"]) != qid:
            return False
    return True


def validate_checkpoint_file(
    checkpoint_path: Path,
    expected_question_id: str,
    expected_fingerprint: str,
    expected_top_k: int = 2,
    expected_retrieval_method: str = "mmr",
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate an existing per-question checkpoint JSON file."""
    if not checkpoint_path.is_file():
        return False, None, "missing"
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, None, f"malformed_json: {exc}"

    if not isinstance(data, dict):
        return False, None, "not_a_dict"
    if str(data.get("question_id", "")) != expected_question_id:
        return False, None, "question_id_mismatch"
    if str(data.get("config_fingerprint", "")) != expected_fingerprint:
        return False, None, "config_fingerprint_mismatch"
    # Require explicit question_id on every provenance record in persisted checkpoints
    prov = data.get("provenance")
    if not isinstance(prov, list) or any(
        not isinstance(p, dict) or str(p.get("question_id", "")) != expected_question_id
        for p in prov
    ):
        return False, None, "provenance_invalid_or_qid_mismatch"
    if not is_record_complete_success(
        data,
        expected_top_k=expected_top_k,
        expected_question_id=expected_question_id,
        expected_retrieval_method=expected_retrieval_method,
    ):
        return False, None, "incomplete_or_failed"
    return True, data, "valid"


class QAGenerationPipeline:
    """Connects QAContextBuilder to an LLMProvider using versioned prompts."""

    def __init__(
        self,
        context_builder: QAContextBuilder,
        provider: LLMProvider,
    ) -> None:
        self.context_builder = context_builder
        self.provider = provider

    def answer_question(
        self,
        question: str,
        retrieval_method: str = "mmr",
        context_top_k: int = 2,
        prompt_name: str = "original_stage2_rag",
        config: Optional[GenerationConfig] = None,
        question_id: str = "",
        query_embedding: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        gen_cfg = config or GenerationConfig()
        prompt_tmpl = get_prompt_template(prompt_name)

        ctx_rec = self.context_builder.build_context(
            question=question,
            retrieval_method=retrieval_method,
            top_k=context_top_k,
            question_id=question_id,
            query_embedding=query_embedding,
        )
        rendered_prompt = prompt_tmpl.render(
            question=ctx_rec["question"],
            context=ctx_rec["context"],
        )

        status = "ok"
        error_msg = ""
        answer_text = ""
        model_digest: Optional[str] = None
        done_reason: Optional[str] = None
        prompt_eval_count: Optional[int] = None
        eval_count: Optional[int] = None
        elapsed_sec = 0.0
        model_used = gen_cfg.model_name

        try:
            gen_res = self.provider.generate(rendered_prompt, gen_cfg)
            answer_text = gen_res.text
            model_used = gen_res.model_name
            model_digest = gen_res.model_digest
            done_reason = gen_res.done_reason
            prompt_eval_count = gen_res.prompt_eval_count
            eval_count = gen_res.eval_count
            elapsed_sec = gen_res.elapsed_sec
            if not isinstance(answer_text, str) or not answer_text.strip():
                status = "error"
                error_msg = "Provider returned an empty final answer."
                answer_text = ""
        except LLMProviderError as exc:
            status = "error"
            error_msg = str(exc)

        return {
            "question_id": ctx_rec["question_id"],
            "question": ctx_rec["question"],
            "answer": answer_text,
            "retrieval_method": ctx_rec["retrieval_method"],
            "context_top_k": ctx_rec["top_k"],
            "prompt_name": prompt_tmpl.name,
            "prompt_version": prompt_tmpl.version,
            "prompt_is_original": prompt_tmpl.is_original,
            "model_name": model_used,
            "model_digest": model_digest or "",
            "temperature": float(gen_cfg.temperature),
            "max_output_tokens": int(gen_cfg.max_output_tokens),
            "generation_status": status,
            "done_reason": done_reason or "",
            "prompt_eval_count": prompt_eval_count,
            "eval_count": eval_count,
            "answer_char_count": len(answer_text),
            "generation_time_seconds": elapsed_sec,
            "error_message": error_msg,
            "context": ctx_rec["context"],
            "provenance": ctx_rec["provenance"],
        }


def run_generation_batch(
    repo_root: Path,
    dataset_name: str = "test_set_2",
    retrieval_method: str = "mmr",
    context_top_k: int = 2,
    prompt_name: str = "original_stage2_rag",
    model_name: str = DEFAULT_PLANNED_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    limit: Optional[int] = 5,
    output_dir: Optional[Path] = None,
    file_prefix: str = "generation_smoke_test",
    run_label: str = "smoke_test",
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    chroma_dir: Optional[Path] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    resume: bool = True,
    questions_df_override: Optional[pd.DataFrame] = None,
    query_embeddings_override: Optional[np.ndarray] = None,
    builder_override: Optional[QAContextBuilder] = None,
    provider_override: Optional[LLMProvider] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    repro_dir = repo_root / "reproduction"
    db_dir = chroma_dir or (repro_dir / "vector_db" / "full_corpus" / collection_name)
    out_dir = output_dir or (repro_dir / "results" / "qa_pipeline" / "generation")
    cache_dir = repro_dir / "results" / "full_corpus" / "cache"

    prompt_tmpl = get_prompt_template(prompt_name)

    if questions_df_override is not None:
        questions_df = questions_df_override.reset_index(drop=True)
    else:
        questions_df = load_benchmark_dataset(dataset_name, repo_root, limit=limit)

    builder = builder_override or QAContextBuilder(
        chroma_dir=db_dir,
        collection_name=collection_name,
        local_files_only=True,
    )
    count_before = int(builder.collection.count())

    provider = provider_override or OllamaProvider(base_url=base_url)
    model_info = provider.check_model_available(model_name)
    resolved_model_digest = str(model_info.get("digest") or "").strip()
    if not resolved_model_digest:
        raise ValueError(
            f"Could not obtain model_digest for '{model_name}' from provider {type(provider).__name__}."
        )
    provider_id = str(getattr(provider, "provider_name", type(provider).__name__)).strip()
    dataset_hash = compute_dataset_content_hash(questions_df)
    prompt_hash = compute_prompt_content_hash(prompt_tmpl.template)
    index_identity = compute_retrieval_index_identity(builder.collection, collection_name)

    cfg_fingerprint, cfg_dict = compute_config_fingerprint(
        dataset_name=dataset_name,
        dataset_content_hash=dataset_hash,
        retrieval_method=retrieval_method,
        context_top_k=context_top_k,
        retrieval_index_identity=index_identity,
        embedding_model_revision=PINNED_MODEL_REVISION,
        prompt_name=prompt_tmpl.name,
        prompt_version=prompt_tmpl.version,
        prompt_content_hash=prompt_hash,
        provider=provider_id,
        model_name=model_name,
        model_digest=resolved_model_digest,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    # Checkpoint directory & configuration fingerprint guard
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg_path = ckpt_dir / "_experiment_config.json"

    if exp_cfg_path.is_file():
        existing_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
        if existing_cfg.get("config_fingerprint") != cfg_fingerprint:
            raise CheckpointConfigMismatchError(
                f"Checkpoint directory {ckpt_dir} belongs to a different configuration "
                f"(existing={existing_cfg.get('config')}, requested={cfg_dict}). "
                "Start a new experiment output directory instead of mixing configurations."
            )
    else:
        atomic_write_json(
            exp_cfg_path,
            {"config_fingerprint": cfg_fingerprint, "config": cfg_dict},
        )

    if query_embeddings_override is not None:
        q_embs = query_embeddings_override
        cache_hit = True
    else:
        suffix = f"_limit{limit}" if limit is not None else ""
        cache_path = cache_dir / f"{dataset_name}{suffix}_query_embeddings.npz"
        q_embs, cache_hit = get_or_compute_query_embeddings(
            questions_df=questions_df,
            cache_path=cache_path,
            local_files_only=True,
        )

    pipeline = QAGenerationPipeline(context_builder=builder, provider=provider)
    gen_cfg = GenerationConfig(
        model_name=model_name,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    ordered_records: List[Dict[str, Any]] = []
    seen_qids: set[str] = set()
    skipped_valid = 0
    newly_completed = 0
    failed_count = 0
    invalid_regenerated = 0

    for idx, qrow in questions_df.iterrows():
        qid = str(qrow["question_id"])
        if qid in seen_qids:
            continue
        seen_qids.add(qid)

        ckpt_path = ckpt_dir / f"{qid}.json"
        if resume and ckpt_path.is_file():
            is_valid, ckpt_data, reason = validate_checkpoint_file(
                ckpt_path,
                expected_question_id=qid,
                expected_fingerprint=cfg_fingerprint,
                expected_top_k=context_top_k,
                expected_retrieval_method=retrieval_method,
            )
            if is_valid and ckpt_data is not None:
                ordered_records.append(ckpt_data)
                skipped_valid += 1
                continue
            if reason == "config_fingerprint_mismatch":
                raise CheckpointConfigMismatchError(
                    f"Checkpoint {ckpt_path} has mismatched config_fingerprint."
                )
            invalid_regenerated += 1

        rec = pipeline.answer_question(
            question=str(qrow["question"]),
            retrieval_method=retrieval_method,
            context_top_k=context_top_k,
            prompt_name=prompt_name,
            config=gen_cfg,
            question_id=qid,
            query_embedding=q_embs[idx],
        )

        # Persist per-question checkpoint atomically ONLY if naturally completed & valid
        if is_record_complete_success(
            rec,
            expected_top_k=context_top_k,
            expected_question_id=qid,
            expected_retrieval_method=retrieval_method,
        ):
            ckpt_payload = {col: rec[col] for col in ANSWER_EXPORT_COLUMNS}
            ckpt_payload["config_fingerprint"] = cfg_fingerprint
            ckpt_payload["provenance"] = [
                {**p, "question_id": qid} for p in rec["provenance"]
            ]
            atomic_write_json(ckpt_path, ckpt_payload)
            newly_completed += 1
        else:
            failed_count += 1

        ordered_records.append(rec)

    count_after = int(builder.collection.count())
    total_elapsed = round(time.perf_counter() - t0, 3)

    # Deterministic final aggregation preserving original question order, no duplicates
    answer_rows: List[Dict[str, Any]] = []
    prov_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    for rec in ordered_records:
        ans_row = {col: rec[col] for col in ANSWER_EXPORT_COLUMNS}
        answer_rows.append(ans_row)
        if not is_record_complete_success(rec):
            error_rows.append(ans_row)
        for p in rec.get("provenance", []):
            prov_rows.append(
                {
                    "question_id": rec["question_id"],
                    "dataset": dataset_name,
                    "retrieval_method": retrieval_method,
                    "top_k": context_top_k,
                    "rank": p["rank"],
                    "chunk_id": p["chunk_id"],
                    "source_filename": p["source_filename"],
                    "document_type": p["document_type"],
                    "chunk_index": p["chunk_index"],
                    "distance": p["distance"],
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / f"{file_prefix}.csv"
    prov_path = out_dir / f"{file_prefix}_provenance.csv"
    meta_path = out_dir / f"{file_prefix}_metadata.json"
    errors_path = out_dir / f"{file_prefix}_errors.csv"
    ckpt_summary_path = out_dir / f"{file_prefix}_checkpoint_summary.json"

    pd.DataFrame(answer_rows, columns=ANSWER_EXPORT_COLUMNS).to_csv(
        answers_path, index=False, encoding="utf-8"
    )
    pd.DataFrame(prov_rows, columns=PROVENANCE_EXPORT_COLUMNS).to_csv(
        prov_path, index=False, encoding="utf-8"
    )
    pd.DataFrame(error_rows, columns=ANSWER_EXPORT_COLUMNS).to_csv(
        errors_path, index=False, encoding="utf-8"
    )

    first_digest = next((r["model_digest"] for r in answer_rows if r["model_digest"]), "")
    checkpoint_summary = {
        "config_fingerprint": cfg_fingerprint,
        "checkpoint_dir": str(ckpt_dir),
        "total_questions": len(answer_rows),
        "skipped_valid_checkpoints": skipped_valid,
        "newly_completed": newly_completed,
        "invalid_checkpoints_regenerated": invalid_regenerated,
        "failed": failed_count,
        "pending": 0,
    }
    atomic_write_json(ckpt_summary_path, checkpoint_summary)

    metadata = {
        "run_label": run_label,
        "config_fingerprint": cfg_fingerprint,
        "planned_final_model": DEFAULT_PLANNED_MODEL,
        "model_used": model_name,
        "model_digest": first_digest,
        "dataset": dataset_name,
        "num_questions": len(answer_rows),
        "retrieval_method": retrieval_method,
        "context_top_k": context_top_k,
        "prompt_name": prompt_tmpl.name,
        "prompt_version": prompt_tmpl.version,
        "prompt_is_original": prompt_tmpl.is_original,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "query_embedding_cache_hit": cache_hit,
        "collection_count_before": count_before,
        "collection_count_after": count_after,
        "num_succeeded": skipped_valid + newly_completed,
        "num_failed": failed_count,
        "checkpoint_summary": checkpoint_summary,
        "total_elapsed_sec": total_elapsed,
        "per_question_elapsed_sec": [r["generation_time_seconds"] for r in answer_rows],
        "answers_csv": str(answers_path),
        "provenance_csv": str(prov_path),
        "errors_csv": str(errors_path),
        "checkpoint_summary_json": str(ckpt_summary_path),
    }
    atomic_write_json(meta_path, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run local Ollama QA generation with checkpoints.")
    parser.add_argument("--dataset", choices=["test_set_1", "test_set_2"], default="test_set_2")
    parser.add_argument("--method", choices=list(VALID_RETRIEVAL_METHODS), default="mmr")
    parser.add_argument("--top-k", type=int, choices=list(VALID_CONTEXT_TOP_K), default=2)
    parser.add_argument("--prompt", choices=list_prompts(), default="original_stage2_rag")
    parser.add_argument("--model", type=str, default=DEFAULT_PLANNED_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--file-prefix", type=str, default="generation_smoke_test")
    parser.add_argument("--run-label", type=str, default="smoke_test")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "reproduction" / "results" / "qa_pipeline" / "generation",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    meta = run_generation_batch(
        repo_root=repo_root,
        dataset_name=args.dataset,
        retrieval_method=args.method,
        context_top_k=args.top_k,
        prompt_name=args.prompt,
        model_name=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_tokens,
        limit=args.limit,
        output_dir=args.output_dir,
        file_prefix=args.file_prefix,
        run_label=args.run_label,
        resume=not args.no_resume,
    )
    print(json.dumps(meta, indent=2))
