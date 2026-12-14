"""
Qwen3-4B `/no_think` diagnostic experiment on ts2_q_001 and ts2_q_002.

Keeps `original_stage2_rag` v1.0 completely unchanged. Appends Qwen3's
`/no_think` soft-switch control (`rendered_prompt + "\\n/no_think"`) at
request time as a clearly labeled experimental control (NOT exact Stage 2
parity). Never modifies ChromaDB, original notebooks, or prior smoke-test
outputs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    get_or_compute_query_embeddings,
    load_benchmark_dataset,
)
from llm_provider import (  # noqa: E402
    DEFAULT_OLLAMA_BASE_URL,
    GenerationConfig,
    LLMProviderError,
    OllamaProvider,
)
from qa_context_builder import PROVENANCE_EXPORT_COLUMNS, QAContextBuilder  # noqa: E402
from qa_prompts import get_prompt_template  # noqa: E402


DIAG_ANSWER_COLUMNS = [
    "question_id",
    "question",
    "answer",
    "retrieval_method",
    "context_top_k",
    "prompt_name",
    "prompt_version",
    "prompt_control",
    "model_name",
    "model_digest",
    "temperature",
    "max_output_tokens",
    "generation_status",
    "done_reason",
    "prompt_eval_count",
    "eval_count",
    "thinking_present",
    "thinking_char_count",
    "answer_char_count",
    "generation_time_seconds",
    "error_message",
]


def run_no_think_diagnostic() -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    repro_dir = repo_root / "reproduction"
    db_dir = repro_dir / "vector_db" / "full_corpus" / DEFAULT_COLLECTION_NAME
    out_dir = repro_dir / "results" / "qa_pipeline" / "generation" / "qwen3_no_think_diagnostic"
    cache_dir = repro_dir / "results" / "full_corpus" / "cache"

    questions_df = load_benchmark_dataset("test_set_2", repo_root, limit=2)
    cache_path = cache_dir / "test_set_2_limit2_query_embeddings.npz"
    q_embs, cache_hit = get_or_compute_query_embeddings(
        questions_df=questions_df,
        cache_path=cache_path,
        local_files_only=True,
    )

    builder = QAContextBuilder(
        chroma_dir=db_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        local_files_only=True,
    )
    count_before = int(builder.collection.count())

    provider = OllamaProvider(base_url=DEFAULT_OLLAMA_BASE_URL, timeout_sec=300.0)
    prompt_tmpl = get_prompt_template("original_stage2_rag")
    gen_cfg = GenerationConfig(
        model_name="qwen3:4b",
        temperature=0.0,
        max_output_tokens=768,
        timeout_sec=300.0,
    )

    t0 = time.perf_counter()
    answer_rows: List[Dict[str, Any]] = []
    prov_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    for idx, qrow in questions_df.iterrows():
        ctx_rec = builder.build_context(
            question=str(qrow["question"]),
            retrieval_method="mmr",
            top_k=2,
            question_id=str(qrow["question_id"]),
            query_embedding=q_embs[idx],
        )
        # Preserve original_stage2_rag v1.0 unchanged; append Qwen3 /no_think soft-switch
        base_prompt = prompt_tmpl.render(
            question=ctx_rec["question"],
            context=ctx_rec["context"],
        )
        controlled_prompt = f"{base_prompt}\n/no_think"

        status = "ok"
        error_msg = ""
        answer_text = ""
        model_digest = ""
        done_reason = ""
        prompt_eval_count = None
        eval_count = None
        thinking_present = False
        thinking_char_count = 0
        elapsed_sec = 0.0

        try:
            gen_res = provider.generate(controlled_prompt, gen_cfg)
            answer_text = gen_res.text
            model_digest = gen_res.model_digest or ""
            done_reason = gen_res.done_reason or ""
            prompt_eval_count = gen_res.prompt_eval_count
            eval_count = gen_res.eval_count
            thinking_present = gen_res.thinking_present
            thinking_char_count = gen_res.thinking_char_count
            elapsed_sec = gen_res.elapsed_sec
        except LLMProviderError as exc:
            status = "error"
            error_msg = str(exc)

        row = {
            "question_id": ctx_rec["question_id"],
            "question": ctx_rec["question"],
            "answer": answer_text,
            "retrieval_method": "mmr",
            "context_top_k": 2,
            "prompt_name": prompt_tmpl.name,
            "prompt_version": prompt_tmpl.version,
            "prompt_control": "append_user_suffix_/no_think",
            "model_name": gen_cfg.model_name,
            "model_digest": model_digest,
            "temperature": gen_cfg.temperature,
            "max_output_tokens": gen_cfg.max_output_tokens,
            "generation_status": status,
            "done_reason": done_reason,
            "prompt_eval_count": prompt_eval_count,
            "eval_count": eval_count,
            "thinking_present": thinking_present,
            "thinking_char_count": thinking_char_count,
            "answer_char_count": len(answer_text),
            "generation_time_seconds": elapsed_sec,
            "error_message": error_msg,
        }
        answer_rows.append(row)
        if status != "ok":
            error_rows.append(row)

        for p in ctx_rec["provenance"]:
            prov_rows.append(
                {
                    "question_id": ctx_rec["question_id"],
                    "dataset": "test_set_2",
                    "retrieval_method": "mmr",
                    "top_k": 2,
                    "rank": p["rank"],
                    "chunk_id": p["chunk_id"],
                    "source_filename": p["source_filename"],
                    "document_type": p["document_type"],
                    "chunk_index": p["chunk_index"],
                    "distance": p["distance"],
                }
            )

    count_after = int(builder.collection.count())
    total_elapsed = round(time.perf_counter() - t0, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "qwen3_4b_no_think_diagnostic.csv"
    prov_path = out_dir / "qwen3_4b_no_think_diagnostic_provenance.csv"
    meta_path = out_dir / "qwen3_4b_no_think_diagnostic_metadata.json"
    errors_path = out_dir / "qwen3_4b_no_think_diagnostic_errors.csv"

    pd.DataFrame(answer_rows, columns=DIAG_ANSWER_COLUMNS).to_csv(
        answers_path, index=False, encoding="utf-8"
    )
    pd.DataFrame(prov_rows, columns=PROVENANCE_EXPORT_COLUMNS).to_csv(
        prov_path, index=False, encoding="utf-8"
    )
    if error_rows:
        pd.DataFrame(error_rows, columns=DIAG_ANSWER_COLUMNS).to_csv(
            errors_path, index=False, encoding="utf-8"
        )

    metadata = {
        "run_label": "qwen3_no_think_diagnostic",
        "exact_original_stage2_parity": False,
        "prompt_control": "Appended '\\n/no_think' suffix to rendered original_stage2_rag v1.0 user message; original_stage2_rag v1.0 template itself unchanged.",
        "model_used": gen_cfg.model_name,
        "model_digest": answer_rows[0]["model_digest"] if answer_rows else "",
        "temperature": gen_cfg.temperature,
        "num_predict": gen_cfg.max_output_tokens,
        "timeout_sec": gen_cfg.timeout_sec,
        "retries": 0,
        "dataset": "test_set_2",
        "question_ids": [r["question_id"] for r in answer_rows],
        "retrieval_method": "mmr",
        "context_top_k": 2,
        "query_embedding_cache_hit": cache_hit,
        "collection_count_before": count_before,
        "collection_count_after": count_after,
        "num_succeeded": sum(1 for r in answer_rows if r["generation_status"] == "ok"),
        "num_failed": len(error_rows),
        "total_elapsed_sec": total_elapsed,
        "per_question_summary": [
            {
                "question_id": r["question_id"],
                "status": r["generation_status"],
                "done_reason": r["done_reason"],
                "prompt_eval_count": r["prompt_eval_count"],
                "eval_count": r["eval_count"],
                "thinking_present": r["thinking_present"],
                "thinking_char_count": r["thinking_char_count"],
                "answer_char_count": r["answer_char_count"],
                "generation_time_seconds": r["generation_time_seconds"],
                "error_message": r["error_message"],
            }
            for r in answer_rows
        ],
        "answers_csv": str(answers_path),
        "provenance_csv": str(prov_path),
        "errors_csv": str(errors_path) if error_rows else None,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(run_no_think_diagnostic(), indent=2))
