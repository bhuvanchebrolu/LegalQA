"""
Reusable QA retrieval-to-context module for the AILQA reproduction.

Connects the existing full-corpus retrieval system (`full_corpus_retrieval.py`
and persisted ChromaDB collection `ailqa_full_corpus_exp_d`) to a future LLM
generation pipeline, reproducing Stage 2 (`lega_qa_new_model_trials.ipynb`)
context construction:
  - Primary config: MMR retrieval, top_k=2, passages joined with "\\n",
    no filenames or metadata inside the context string.
  - Controlled experiment configs: cosine/mmr x top_k in {2, 5}.

Stops strictly at context construction (no LLM calls, no answer generation,
no modifications to existing ChromaDB collections or datasets).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from embedding_smoke_test import MODEL_NAME  # noqa: E402
from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    EXPECTED_EMBEDDING_DIM,
    PINNED_MODEL_REVISION,
    PinnedMxbaiQueryEncoder,
    connect_full_corpus_collection,
    get_or_compute_query_embeddings,
    load_benchmark_dataset,
)
from pilot_indexing import maximal_marginal_relevance  # noqa: E402

VALID_CONTEXT_TOP_K = (2, 5)
VALID_RETRIEVAL_METHODS = ("cosine", "mmr")

CONTEXT_EXPORT_COLUMNS = [
    "question_id",
    "question",
    "dataset",
    "retrieval_method",
    "top_k",
    "num_passages",
    "context",
]

PROVENANCE_EXPORT_COLUMNS = [
    "question_id",
    "dataset",
    "retrieval_method",
    "top_k",
    "rank",
    "chunk_id",
    "source_filename",
    "document_type",
    "chunk_index",
    "distance",
]


def validate_query_embedding(vec: np.ndarray) -> np.ndarray:
    """Validate that a query embedding has dimension 1024 and all finite float32 values."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.shape[0] != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"Invalid query embedding shape {arr.shape}; "
            f"expected ({EXPECTED_EMBEDDING_DIM},)"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Query embedding contains non-finite values (NaN or Inf).")
    return arr


def format_context(passages: Sequence[str]) -> str:
    """
    Join ordered passage texts with newline characters (exact Stage 2 parity).
    Contains no filenames, chunk IDs, or metadata.
    """
    if not passages:
        return ""
    return "\n".join(str(p) for p in passages)


def build_context_record(
    question: str,
    retrieved_items: Sequence[Dict[str, Any]],
    retrieval_method: str = "mmr",
    top_k: int = 2,
    question_id: str = "",
) -> Dict[str, Any]:
    """Assemble context and separate provenance from ordered retrieval items."""
    if retrieval_method not in VALID_RETRIEVAL_METHODS:
        raise ValueError(
            f"retrieval_method must be one of {VALID_RETRIEVAL_METHODS}, got '{retrieval_method}'"
        )
    if top_k not in VALID_CONTEXT_TOP_K:
        raise ValueError(
            f"top_k must be one of {VALID_CONTEXT_TOP_K}, got {top_k}"
        )

    sliced = list(retrieved_items)[:top_k]
    passages: List[str] = []
    chunk_ids: List[str] = []
    distances: List[Optional[float]] = []
    provenance: List[Dict[str, Any]] = []

    for rank, item in enumerate(sliced, start=1):
        passage_text = str(item["passage"])
        cid = str(item["chunk_id"])
        dist_raw = item.get("distance", None)
        dist_val = round(float(dist_raw), 6) if dist_raw is not None else None

        passages.append(passage_text)
        chunk_ids.append(cid)
        distances.append(dist_val)
        provenance.append(
            {
                "rank": int(rank),
                "chunk_id": cid,
                "source_filename": str(item.get("source_filename", "")),
                "document_type": str(item.get("document_type", "")),
                "chunk_index": int(item.get("chunk_index", -1)),
                "distance": dist_val,
            }
        )

    return {
        "question_id": str(question_id),
        "question": str(question).strip(),
        "retrieval_method": retrieval_method,
        "top_k": int(top_k),
        "num_passages": len(passages),
        "passages": passages,
        "context": format_context(passages),
        "chunk_ids": chunk_ids,
        "distances": distances,
        "provenance": provenance,
    }


class QAContextBuilder:
    """
    Reusable read-only retrieval-to-context builder backed by the persisted
    ChromaDB collection and pinned Mxbai query encoder.
    """

    def __init__(
        self,
        collection: Any = None,
        encoder: Any = None,
        chroma_dir: Optional[Path] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        mmr_fetch_k: int = 20,
        mmr_lambda: float = 0.5,
        local_files_only: bool = True,
    ) -> None:
        self._client = None
        self._collection = collection
        self._encoder = encoder
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.mmr_fetch_k = mmr_fetch_k
        self.mmr_lambda = mmr_lambda
        self.local_files_only = local_files_only

    @property
    def collection(self) -> Any:
        if self._collection is None:
            repo_root = Path(__file__).resolve().parents[2]
            db_dir = self.chroma_dir or (
                repo_root / "reproduction" / "vector_db" / "full_corpus" / self.collection_name
            )
            self._client, self._collection = connect_full_corpus_collection(
                db_dir, self.collection_name
            )
        return self._collection

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = PinnedMxbaiQueryEncoder(
                model_name=MODEL_NAME,
                revision=PINNED_MODEL_REVISION,
                device="cpu",
                local_files_only=self.local_files_only,
            )
        return self._encoder

    def build_context(
        self,
        question: str,
        retrieval_method: str = "mmr",
        top_k: int = 2,
        question_id: str = "",
        query_embedding: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if retrieval_method not in VALID_RETRIEVAL_METHODS:
            raise ValueError(
                f"retrieval_method must be one of {VALID_RETRIEVAL_METHODS}, got '{retrieval_method}'"
            )
        if top_k not in VALID_CONTEXT_TOP_K:
            raise ValueError(
                f"top_k must be one of {VALID_CONTEXT_TOP_K}, got {top_k}"
            )

        q_clean = str(question).strip()
        if query_embedding is None:
            raw_emb = self.encoder.encode_queries([q_clean])[0]
        else:
            raw_emb = query_embedding
        q_vec = validate_query_embedding(raw_emb)
        q_list = q_vec.tolist()

        col = self.collection
        col_count = int(col.count())
        if col_count == 0:
            return build_context_record(
                question=q_clean,
                retrieved_items=[],
                retrieval_method=retrieval_method,
                top_k=top_k,
                question_id=question_id,
            )

        retrieved_items: List[Dict[str, Any]] = []
        if retrieval_method == "cosine":
            res = col.query(
                query_embeddings=[q_list],
                n_results=min(top_k, col_count),
                include=["documents", "metadatas", "distances"],
            )
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            for cid, cdoc, cmeta, cdist in zip(ids, docs, metas, dists):
                retrieved_items.append(
                    {
                        "chunk_id": str(cid),
                        "passage": str(cdoc),
                        "source_filename": str(cmeta.get("source_filename", "")),
                        "document_type": str(cmeta.get("document_type", "")),
                        "chunk_index": int(cmeta.get("chunk_index", -1)),
                        "distance": float(cdist),
                    }
                )
        else:
            fk = min(max(self.mmr_fetch_k, top_k), col_count)
            cand = col.query(
                query_embeddings=[q_list],
                n_results=fk,
                include=["documents", "metadatas", "distances", "embeddings"],
            )
            c_ids = (cand.get("ids") or [[]])[0]
            c_docs = (cand.get("documents") or [[]])[0]
            c_metas = (cand.get("metadatas") or [[]])[0]
            c_dists = (cand.get("distances") or [[]])[0]
            c_embs_raw = (cand.get("embeddings") or [[]])[0]

            if len(c_ids) > 0:
                c_embs = np.asarray(c_embs_raw, dtype=np.float32)
                mmr_idxs = maximal_marginal_relevance(
                    q_vec, c_embs, k=min(top_k, len(c_ids)), lambda_mult=self.mmr_lambda
                )
                for sel_i in mmr_idxs:
                    retrieved_items.append(
                        {
                            "chunk_id": str(c_ids[sel_i]),
                            "passage": str(c_docs[sel_i]),
                            "source_filename": str(c_metas[sel_i].get("source_filename", "")),
                            "document_type": str(c_metas[sel_i].get("document_type", "")),
                            "chunk_index": int(c_metas[sel_i].get("chunk_index", -1)),
                            "distance": float(c_dists[sel_i]),
                        }
                    )

        return build_context_record(
            question=q_clean,
            retrieved_items=retrieved_items,
            retrieval_method=retrieval_method,
            top_k=top_k,
            question_id=question_id,
        )


def build_context(
    question: str,
    retrieval_method: str = "mmr",
    top_k: int = 2,
    builder: Optional[QAContextBuilder] = None,
) -> Dict[str, Any]:
    """Convenience wrapper around QAContextBuilder.build_context."""
    active_builder = builder or QAContextBuilder()
    return active_builder.build_context(
        question=question,
        retrieval_method=retrieval_method,
        top_k=top_k,
    )


def run_context_export(
    repo_root: Path,
    dataset_name: str = "test_set_2",
    method: str = "both",
    top_k: int = 2,
    limit: Optional[int] = None,
    chroma_dir: Optional[Path] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    output_dir: Optional[Path] = None,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if top_k not in VALID_CONTEXT_TOP_K:
        raise ValueError(f"top_k must be one of {VALID_CONTEXT_TOP_K}, got {top_k}")
    if method not in ("cosine", "mmr", "both"):
        raise ValueError(f"method must be 'cosine', 'mmr', or 'both', got '{method}'")

    repro_dir = repo_root / "reproduction"
    db_dir = chroma_dir or (repro_dir / "vector_db" / "full_corpus" / collection_name)
    out_dir = output_dir or (repro_dir / "results" / "qa_pipeline" / "context")
    cache_dir = repro_dir / "results" / "full_corpus" / "cache"

    questions_df = load_benchmark_dataset(dataset_name, repo_root, limit=limit)
    suffix = f"_limit{limit}" if limit is not None else ""
    cache_path = cache_dir / f"{dataset_name}{suffix}_query_embeddings.npz"

    q_embs, cache_hit = get_or_compute_query_embeddings(
        questions_df=questions_df,
        cache_path=cache_path,
        local_files_only=local_files_only,
    )

    builder = QAContextBuilder(
        chroma_dir=db_dir,
        collection_name=collection_name,
        local_files_only=local_files_only,
    )
    count_before = int(builder.collection.count())

    methods_to_run = ["cosine", "mmr"] if method == "both" else [method]
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_files: Dict[str, str] = {}

    for m in methods_to_run:
        ctx_rows: List[Dict[str, Any]] = []
        prov_rows: List[Dict[str, Any]] = []

        for idx, qrow in questions_df.iterrows():
            rec = builder.build_context(
                question=str(qrow["question"]),
                retrieval_method=m,
                top_k=top_k,
                question_id=str(qrow["question_id"]),
                query_embedding=q_embs[idx],
            )
            ctx_rows.append(
                {
                    "question_id": rec["question_id"],
                    "question": rec["question"],
                    "dataset": dataset_name,
                    "retrieval_method": m,
                    "top_k": top_k,
                    "num_passages": rec["num_passages"],
                    "context": rec["context"],
                }
            )
            for p in rec["provenance"]:
                prov_rows.append(
                    {
                        "question_id": rec["question_id"],
                        "dataset": dataset_name,
                        "retrieval_method": m,
                        "top_k": top_k,
                        "rank": p["rank"],
                        "chunk_id": p["chunk_id"],
                        "source_filename": p["source_filename"],
                        "document_type": p["document_type"],
                        "chunk_index": p["chunk_index"],
                        "distance": p["distance"],
                    }
                )

        ctx_path = out_dir / f"qa_context_{dataset_name}_{m}_top{top_k}{suffix}.csv"
        prov_path = out_dir / f"qa_provenance_{dataset_name}_{m}_top{top_k}{suffix}.csv"

        pd.DataFrame(ctx_rows, columns=CONTEXT_EXPORT_COLUMNS).to_csv(
            ctx_path, index=False, encoding="utf-8"
        )
        pd.DataFrame(prov_rows, columns=PROVENANCE_EXPORT_COLUMNS).to_csv(
            prov_path, index=False, encoding="utf-8"
        )
        exported_files[f"{m}_context"] = str(ctx_path)
        exported_files[f"{m}_provenance"] = str(prov_path)

    count_after = int(builder.collection.count())
    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "dataset": dataset_name,
        "num_questions": int(len(questions_df)),
        "methods": methods_to_run,
        "top_k": top_k,
        "cache_hit": cache_hit,
        "collection_count_before": count_before,
        "collection_count_after": count_after,
        "elapsed_sec": elapsed,
        "exported_files": exported_files,
    }


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build and export QA retrieval contexts (no LLM generation)."
    )
    parser.add_argument(
        "--dataset",
        choices=["test_set_1", "test_set_2"],
        default="test_set_2",
    )
    parser.add_argument(
        "--method",
        choices=["cosine", "mmr", "both"],
        default="both",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        choices=list(VALID_CONTEXT_TOP_K),
        default=2,
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "reproduction" / "results" / "qa_pipeline" / "context",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    res = run_context_export(
        repo_root=repo_root,
        dataset_name=args.dataset,
        method=args.method,
        top_k=args.top_k,
        limit=args.limit,
        output_dir=args.output_dir,
    )
    for k, v in res.items():
        print(f"{k}: {v}")
