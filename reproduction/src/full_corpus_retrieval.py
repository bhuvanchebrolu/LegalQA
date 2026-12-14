"""
Standalone full-corpus retrieval module for the AILQA reproduction.

Connects to the persistent full-corpus ChromaDB collection:
  reproduction/vector_db/full_corpus/ailqa_full_corpus_exp_d

Preserves the exact AILQA embedding configuration:
  - Model      : mixedbread-ai/mxbai-embed-large-v1
  - Revision   : b33106f585b9ce46904ad7443a3b52b7a63e231c
  - Dimension  : 1024
  - Dtype      : float32 (CPU inference)
  - Prefixes   : None
  - Normalize  : False

Reuses `maximal_marginal_relevance` from `pilot_indexing.py` and `MODEL_NAME`
from `embedding_smoke_test.py`. Never modifies existing indexes or datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Prevent Rust fast-tokenizer thread spikes on CPU
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from embedding_smoke_test import MODEL_NAME  # noqa: E402
from pilot_indexing import maximal_marginal_relevance  # noqa: E402


PINNED_MODEL_REVISION = "b33106f585b9ce46904ad7443a3b52b7a63e231c"
DEFAULT_COLLECTION_NAME = "ailqa_full_corpus_exp_d"
EXPECTED_EMBEDDING_DIM = 1024
VALID_TOP_K_VALUES = (1, 3, 5, 10)

EXPORT_COLUMNS = [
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
]


class PinnedMxbaiQueryEncoder:
    """
    CPU float32 query encoder pinned to the exact AILQA model revision.
    No query prefixes and no embedding normalization.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        revision: str = PINNED_MODEL_REVISION,
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.model = SentenceTransformer(
            model_name,
            revision=revision,
            device=device,
            local_files_only=local_files_only,
            model_kwargs={"dtype": torch.float32},
        )
        obs_dim = (
            self.model.get_embedding_dimension()
            if hasattr(self.model, "get_embedding_dimension")
            else self.model.get_sentence_embedding_dimension()
        )
        if obs_dim != EXPECTED_EMBEDDING_DIM:
            raise RuntimeError(
                f"Expected {EXPECTED_EMBEDDING_DIM}-dim embeddings, got {obs_dim}"
            )

    def encode_queries(
        self, queries: Sequence[str], batch_size: int = 8
    ) -> np.ndarray:
        cleaned = [str(q).strip() for q in queries]
        with torch.inference_mode():
            embs = self.model.encode(
                cleaned,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
                convert_to_numpy=True,
            )
        arr = np.asarray(embs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (len(cleaned), EXPECTED_EMBEDDING_DIM):
            raise ValueError(
                f"Unexpected query embedding shape {arr.shape}; "
                f"expected {(len(cleaned), EXPECTED_EMBEDDING_DIM)}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Non-finite values (NaN/Inf) in query embeddings.")
        return arr


def load_benchmark_dataset(
    dataset_name: str,
    repo_root: Path,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load Test Set 1 (50 questions) or Test Set 2 (100 questions) into a
    standardized DataFrame with deterministic `question_id`.
    """
    if dataset_name == "test_set_1":
        path = repo_root / "Test Set 1" / "test_questions_50.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Test Set 1 CSV not found: {path}")
        raw = pd.read_csv(path)
        # Drop trailing unnamed empty columns
        raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed:")]
        for req in ("question", "ground_truth"):
            if req not in raw.columns:
                raise ValueError(f"Missing column '{req}' in {path}")
        df = pd.DataFrame(
            {
                "question_id": [f"ts1_q_{i + 1:02d}" for i in range(len(raw))],
                "question": raw["question"].astype(str).str.strip(),
                "reference_answer": raw["ground_truth"].astype(str).str.strip(),
                "category": "",
                "dataset": "test_set_1",
            }
        )
    elif dataset_name == "test_set_2":
        path = repo_root / "Test Set 2" / "test_questions_100.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Test Set 2 CSV not found: {path}")
        raw = pd.read_csv(path)
        for req in ("question", "answer", "type"):
            if req not in raw.columns:
                raise ValueError(f"Missing column '{req}' in {path}")
        df = pd.DataFrame(
            {
                "question_id": [f"ts2_q_{i + 1:03d}" for i in range(len(raw))],
                "question": raw["question"].astype(str).str.strip(),
                "reference_answer": raw["answer"].astype(str).str.strip(),
                "category": raw["type"].astype(str).str.strip(),
                "dataset": "test_set_2",
            }
        )
    else:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Choose 'test_set_1' or 'test_set_2'."
        )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        df = df.iloc[:limit].reset_index(drop=True)

    return df


def _questions_fingerprint(
    question_ids: Sequence[str],
    questions: Sequence[str],
    model_name: str,
    revision: str,
) -> str:
    h = hashlib.sha256()
    h.update(f"{model_name}@{revision}\n".encode("utf-8"))
    for qid, qtxt in zip(question_ids, questions):
        h.update(f"{qid}\t{qtxt}\n".encode("utf-8"))
    return h.hexdigest()


def get_or_compute_query_embeddings(
    questions_df: pd.DataFrame,
    cache_path: Path,
    encoder: Optional[PinnedMxbaiQueryEncoder] = None,
    model_name: str = MODEL_NAME,
    revision: str = PINNED_MODEL_REVISION,
    local_files_only: bool = True,
    batch_size: int = 8,
) -> Tuple[np.ndarray, bool]:
    """
    Return `(embeddings, cache_hit)`. Validates fingerprint, shape, dtype,
    and finiteness before trusting a cached `.npz` file.
    """
    qids = questions_df["question_id"].tolist()
    qtxts = questions_df["question"].tolist()
    fp = _questions_fingerprint(qids, qtxts, model_name, revision)

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_fp = str(data["fingerprint"].item()) if "fingerprint" in data else ""
            if cached_fp == fp and "embeddings" in data:
                arr = np.asarray(data["embeddings"], dtype=np.float32)
                if (
                    arr.shape == (len(qids), EXPECTED_EMBEDDING_DIM)
                    and bool(np.all(np.isfinite(arr)))
                ):
                    return arr, True

    enc = encoder or PinnedMxbaiQueryEncoder(
        model_name=model_name,
        revision=revision,
        device="cpu",
        local_files_only=local_files_only,
    )
    arr = enc.encode_queries(qtxts, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        embeddings=arr,
        fingerprint=np.array(fp),
        model_name=np.array(model_name),
        model_revision=np.array(revision),
    )
    return arr, False


def connect_full_corpus_collection(
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Tuple[chromadb.PersistentClient, chromadb.Collection]:
    if not chroma_dir.is_dir():
        raise FileNotFoundError(f"ChromaDB directory not found: {chroma_dir}")
    client = chromadb.PersistentClient(path=str(chroma_dir))
    available = [c.name for c in client.list_collections()]
    if collection_name not in available:
        raise ValueError(
            f"Collection '{collection_name}' not found in {chroma_dir}. Available: {available}"
        )
    col = client.get_collection(collection_name)
    if col.count() == 0:
        raise RuntimeError(f"Collection '{collection_name}' is empty.")
    return client, col


def retrieve_for_dataset(
    col: chromadb.Collection,
    questions_df: pd.DataFrame,
    query_embeddings: np.ndarray,
    top_k: int = 5,
    method: str = "cosine",
    mmr_fetch_k: int = 20,
    mmr_lambda: float = 0.5,
) -> pd.DataFrame:
    if top_k not in VALID_TOP_K_VALUES:
        raise ValueError(f"top_k must be one of {VALID_TOP_K_VALUES}, got {top_k}")
    if method not in ("cosine", "mmr"):
        raise ValueError(f"method must be 'cosine' or 'mmr', got '{method}'")

    col_count = col.count()
    rows: List[Dict[str, object]] = []

    for idx, qrow in questions_df.iterrows():
        q_vec = query_embeddings[idx]
        q_list = q_vec.tolist()

        if method == "cosine":
            res = col.query(
                query_embeddings=[q_list],
                n_results=min(top_k, col_count),
                include=["documents", "metadatas", "distances"],
            )
            ids = res["ids"][0]
            docs = res["documents"][0]
            metas = res["metadatas"][0]
            dists = res["distances"][0]

            for rank, (cid, cdoc, cmeta, cdist) in enumerate(
                zip(ids, docs, metas, dists), start=1
            ):
                rows.append(
                    {
                        "question_id": qrow["question_id"],
                        "question": qrow["question"],
                        "dataset": qrow["dataset"],
                        "retrieval_method": "cosine",
                        "rank": int(rank),
                        "chunk_id": str(cid),
                        "source_filename": str(cmeta["source_filename"]),
                        "document_type": str(cmeta["document_type"]),
                        "chunk_index": int(cmeta["chunk_index"]),
                        "distance": round(float(cdist), 6),
                        "retrieved_passage": str(cdoc),
                    }
                )
        else:
            fk = min(max(mmr_fetch_k, top_k), col_count)
            cand = col.query(
                query_embeddings=[q_list],
                n_results=fk,
                include=["documents", "metadatas", "distances", "embeddings"],
            )
            c_ids = cand["ids"][0]
            c_docs = cand["documents"][0]
            c_metas = cand["metadatas"][0]
            c_dists = cand["distances"][0]
            c_embs = np.asarray(cand["embeddings"][0], dtype=np.float32)

            mmr_idxs = maximal_marginal_relevance(
                q_vec, c_embs, k=min(top_k, fk), lambda_mult=mmr_lambda
            )
            for rank, sel_i in enumerate(mmr_idxs, start=1):
                rows.append(
                    {
                        "question_id": qrow["question_id"],
                        "question": qrow["question"],
                        "dataset": qrow["dataset"],
                        "retrieval_method": "mmr",
                        "rank": int(rank),
                        "chunk_id": str(c_ids[sel_i]),
                        "source_filename": str(c_metas[sel_i]["source_filename"]),
                        "document_type": str(c_metas[sel_i]["document_type"]),
                        "chunk_index": int(c_metas[sel_i]["chunk_index"]),
                        "distance": round(float(c_dists[sel_i]), 6),
                        "retrieved_passage": str(c_docs[sel_i]),
                    }
                )

    out_df = (
        pd.DataFrame(rows, columns=EXPORT_COLUMNS)
        .sort_values(["question_id", "rank"], kind="mergesort")
        .reset_index(drop=True)
    )
    return out_df


def run_retrieval_pipeline(
    repo_root: Path,
    dataset_name: str,
    top_k: int = 5,
    method: str = "cosine",
    chroma_dir: Optional[Path] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    output_dir: Optional[Path] = None,
    mmr_fetch_k: int = 20,
    mmr_lambda: float = 0.5,
    limit: Optional[int] = None,
    local_files_only: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    repro_dir = repo_root / "reproduction"
    db_dir = chroma_dir or (repro_dir / "vector_db" / "full_corpus" / collection_name)
    out_dir = output_dir or (repro_dir / "results" / "full_corpus")
    cache_dir = out_dir / "cache"

    questions_df = load_benchmark_dataset(dataset_name, repo_root, limit=limit)
    suffix = f"_limit{limit}" if limit is not None else ""
    cache_path = cache_dir / f"{dataset_name}{suffix}_query_embeddings.npz"

    q_embs, cache_hit = get_or_compute_query_embeddings(
        questions_df=questions_df,
        cache_path=cache_path,
        local_files_only=local_files_only,
    )

    client, col = connect_full_corpus_collection(db_dir, collection_name)
    methods_to_run = ["cosine", "mmr"] if method == "both" else [method]
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_files: Dict[str, str] = {}

    for m in methods_to_run:
        res_df = retrieve_for_dataset(
            col=col,
            questions_df=questions_df,
            query_embeddings=q_embs,
            top_k=top_k,
            method=m,
            mmr_fetch_k=mmr_fetch_k,
            mmr_lambda=mmr_lambda,
        )
        csv_name = f"retrieval_{m}_{dataset_name}{suffix}_top{top_k}.csv"
        csv_path = out_dir / csv_name
        res_df.to_csv(csv_path, index=False, encoding="utf-8")
        exported_files[m] = str(csv_path)

    return {
        "dataset": dataset_name,
        "num_questions": int(len(questions_df)),
        "collection_name": collection_name,
        "collection_count": int(col.count()),
        "top_k": int(top_k),
        "methods": methods_to_run,
        "query_cache_hit": cache_hit,
        "query_cache_path": str(cache_path),
        "exported_files": exported_files,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Query the AILQA full-corpus ChromaDB index (cosine and optional MMR)."
    )
    parser.add_argument(
        "--dataset",
        choices=["test_set_1", "test_set_2"],
        required=True,
        help="Benchmark dataset to query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        choices=list(VALID_TOP_K_VALUES),
        default=5,
        help="Number of retrieved passages per question (1, 3, 5, or 10).",
    )
    parser.add_argument(
        "--method",
        choices=["cosine", "mmr", "both"],
        default="cosine",
        help="Retrieval method: cosine, mmr, or both.",
    )
    parser.add_argument("--mmr-fetch-k", type=int, default=20)
    parser.add_argument("--mmr-lambda", type=float, default=0.5)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions (useful for smoke tests).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=None,
        help="Override persistent ChromaDB directory.",
    )
    parser.add_argument("--collection-name", type=str, default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run_retrieval_pipeline(
        repo_root=args.repo_root,
        dataset_name=args.dataset,
        top_k=args.top_k,
        method=args.method,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection_name,
        output_dir=args.output_dir,
        mmr_fetch_k=args.mmr_fetch_k,
        mmr_lambda=args.mmr_lambda,
        limit=args.limit,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
