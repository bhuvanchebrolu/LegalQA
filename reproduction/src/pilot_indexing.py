"""
Task 5: Build and Validate a Pilot AILQA ChromaDB Index.

Reuses:
  - OriginalAILQAEmbeddings, MODEL_NAME, get_process_rss_mb, get_dir_size_mb
    from reproduction/src/embedding_smoke_test.py
  - select_stratified_sample, langchain_character_split, recursive_character_split,
    MAX_SEQ_LENGTH from reproduction/src/chunking_analysis.py

Builds three separate persistent ChromaDB collections under
reproduction/vector_db/pilot/:
  1. ailqa_pilot_original_a  (Original A: default sep='\n\n', 5000/150)
  2. ailqa_pilot_original_b  (Original B: sep='.', 1000/250)
  3. ailqa_pilot_exp_d       (Experimental D: recursive sentence-aware, 1500/150)

Features:
  - Resumable batch checkpointing (never overwrites existing collections unless
    --rebuild is explicitly provided; skips already-indexed chunk IDs).
  - CPU float32 inference using mixedbread-ai/mxbai-embed-large-v1 (unnormalized,
    no custom query/document prefixes, identical model for documents and queries).
  - Explicit dimension (1024) and finiteness validation prior to insertion.
  - Persistence verification (close client, reopen from disk, verify counts).
  - Top-5 cosine retrieval + client-side MMR retrieval smoke tests on 20
    stratified Test Set 2 questions (4 per legal category).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sys
import time

# Prevent Rust fast tokenizer thread-pool RAM spikes on multi-megabyte legal documents
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import chromadb
import numpy as np
import pandas as pd
import psutil
import torch
from transformers import AutoTokenizer

# Reuse existing Task 3 & Task 4 modules
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from chunking_analysis import (  # noqa: E402
    MAX_SEQ_LENGTH,
    SampleDoc,
    langchain_character_split,
    recursive_character_split,
    select_stratified_sample,
)
from embedding_smoke_test import (  # noqa: E402
    MODEL_NAME,
    OriginalAILQAEmbeddings,
    get_dir_size_mb,
    get_process_rss_mb,
)


@dataclass
class CollectionSpec:
    name: str
    config_key: str
    description: str
    separator_behavior: str
    chunk_size: int
    chunk_overlap: int
    encode_batch_size: int
    checkpoint_batch_size: int
    split_fn: Callable[[str], List[str]]


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: Dict[str, object]


def get_collection_specs() -> List[CollectionSpec]:
    return [
        CollectionSpec(
            name="ailqa_pilot_original_a",
            config_key="original_a_default_5000_150",
            description="Original A: CharacterTextSplitter(chunk_size=5000, chunk_overlap=150)",
            separator_behavior=(
                "Default separator '\\n\\n'. Because 100% of Dataset_For_Context files are "
                "single-line (zero newlines), exact LangChain CharacterTextSplitter produces "
                "1 unsplit chunk per document."
            ),
            chunk_size=5000,
            chunk_overlap=150,
            encode_batch_size=1,
            checkpoint_batch_size=5,
            split_fn=lambda t: langchain_character_split(
                t, separator="\n\n", chunk_size=5000, chunk_overlap=150
            ),
        ),
        CollectionSpec(
            name="ailqa_pilot_original_b",
            config_key="original_b_period_1000_250",
            description="Original B: CharacterTextSplitter(separator='.', chunk_size=1000, chunk_overlap=250)",
            separator_behavior=(
                "Explicit separator '.' matching Codes/legal_question_answering.ipynb Cell 4. "
                "Splits on periods and merges segments up to 1,000 chars with 250-char overlap."
            ),
            chunk_size=1000,
            chunk_overlap=250,
            encode_batch_size=16,
            checkpoint_batch_size=32,
            split_fn=lambda t: langchain_character_split(
                t, separator=".", chunk_size=1000, chunk_overlap=250
            ),
        ),
        CollectionSpec(
            name="ailqa_pilot_exp_d",
            config_key="exp_d_recursive_1500_150",
            description="Experimental D: Recursive sentence-aware splitter (chunk_size=1500, chunk_overlap=150)",
            separator_behavior=(
                "RecursiveCharacterTextSplitter with separators ('\\n\\n', '\\n', '. ', '.', "
                "'; ', ', ', ' ', ''), chunk_size=1500, chunk_overlap=150."
            ),
            chunk_size=1500,
            chunk_overlap=150,
            encode_batch_size=8,
            checkpoint_batch_size=32,
            split_fn=lambda t: recursive_character_split(
                t, chunk_size=1500, chunk_overlap=150
            ),
        ),
    ]


def locate_chunk_spans(doc_text: str, chunks: Sequence[str]) -> List[Tuple[int, int]]:
    """
    Recover exact character offsets (chunk_start, chunk_end) in doc_text for
    chunks generated by the Task 4 split functions, accounting for chunk overlap.
    """
    spans: List[Tuple[int, int]] = []
    search_cursor = 0
    doc_len = len(doc_text)

    for chunk in chunks:
        c_len = len(chunk)
        # Try exact match from search_cursor onward
        pos = doc_text.find(chunk, search_cursor)
        if pos == -1 and search_cursor > 0:
            # Handle overlap step-back if needed
            pos = doc_text.find(chunk, max(0, search_cursor - 500))
        if pos == -1:
            # Fallback: match leading anchor (first 48 chars)
            anchor = chunk[: min(48, c_len)]
            pos = doc_text.find(anchor, max(0, search_cursor - 500))
            if pos == -1:
                pos = doc_text.find(anchor)
        if pos == -1:
            pos = min(search_cursor, doc_len)

        end_pos = min(doc_len, pos + c_len)
        spans.append((pos, end_pos))
        # Advance cursor modestly so overlapping next chunk can still match
        search_cursor = pos + 1

    return spans


def audit_pilot_duplicates(
    pilot_docs: Sequence[SampleDoc], corpus_dir: Path
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Check duplicate relationships without removing any documents:
      1. Exact SHA-256 duplicates within the 45-document pilot set.
      2. Exact SHA-256 duplicates of pilot documents anywhere in the full
         7,221-document corpus.
    """
    pilot_hashes: Dict[str, List[str]] = defaultdict(list)
    pilot_hash_set = set()
    for doc in pilot_docs:
        raw = (corpus_dir / doc.filename).read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        pilot_hashes[h].append(doc.filename)
        pilot_hash_set.add(h)

    within_pilot_dups = {h: flist for h, flist in pilot_hashes.items() if len(flist) > 1}

    corpus_matches: Dict[str, List[str]] = defaultdict(list)
    with os.scandir(corpus_dir) as entries:
        for entry in entries:
            if not entry.is_file() or not entry.name.lower().endswith(".txt"):
                continue
            raw = Path(entry.path).read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            if h in pilot_hash_set:
                corpus_matches[h].append(entry.name)

    pilot_to_corpus_dups: Dict[str, List[str]] = {}
    for h, flist in corpus_matches.items():
        if len(flist) > 1:
            for pfile in pilot_hashes[h]:
                pilot_to_corpus_dups[pfile] = sorted(flist)

    return within_pilot_dups, pilot_to_corpus_dups


def build_chunks_for_spec(
    pilot_docs: Sequence[SampleDoc],
    spec: CollectionSpec,
) -> Tuple[List[ChunkRecord], List[str]]:
    records: List[ChunkRecord] = []
    failed_docs: List[str] = []

    for doc in pilot_docs:
        doc_id = Path(doc.filename).stem
        try:
            chunks = spec.split_fn(doc.text)
            spans = locate_chunk_spans(doc.text, chunks)
            for idx, (chunk_text, (c_start, c_end)) in enumerate(zip(chunks, spans)):
                chunk_id = f"{doc_id}__chunk_{idx:05d}"
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        metadata={
                            "document_id": doc_id,
                            "source_filename": doc.filename,
                            "document_type": doc.category,
                            "chunk_index": int(idx),
                            "chunk_start": int(c_start),
                            "chunk_end": int(c_end),
                            "chunking_configuration": spec.config_key,
                        },
                    )
                )
        except Exception as exc:
            failed_docs.append(f"{doc.filename}: {exc}")

    return records, failed_docs


def compute_token_truncation_stats(
    chunks: Sequence[ChunkRecord], tokenizer
) -> Dict[str, float]:
    n_chunks = len(chunks)
    tok_counts: List[int] = []
    short_batch: List[str] = []

    def flush_short_batch() -> None:
        if not short_batch:
            return
        enc = tokenizer(
            short_batch,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        tok_counts.extend(len(ids) for ids in enc["input_ids"])
        short_batch.clear()

    for c in chunks:
        if len(c.text) > 5000:
            flush_short_batch()
            # Tokenize very large unsplit documents one at a time in 50k-char windows
            # to avoid Rust fast-tokenizer memory spikes on multi-megabyte texts
            if len(c.text) > 100_000:
                total_t = 2  # [CLS] + [SEP]
                step = 50_000
                for off in range(0, len(c.text), step):
                    ids = tokenizer.encode(
                        c.text[off : off + step],
                        add_special_tokens=False,
                        truncation=False,
                    )
                    total_t += len(ids)
                tok_counts.append(total_t)
            else:
                ids = tokenizer.encode(c.text, add_special_tokens=True, truncation=False)
                tok_counts.append(len(ids))
        else:
            short_batch.append(c.text)
            if len(short_batch) >= 32:
                flush_short_batch()

    flush_short_batch()

    arr = np.asarray(tok_counts, dtype=np.int64)
    exceed = arr > MAX_SEQ_LENGTH
    dropped = np.maximum(0, arr - MAX_SEQ_LENGTH)
    total_tok = int(np.sum(arr))
    total_dropped = int(np.sum(dropped))
    return {
        "n_chunks": float(n_chunks),
        "mean_tokens": float(np.mean(arr)) if n_chunks else 0.0,
        "median_tokens": float(np.median(arr)) if n_chunks else 0.0,
        "max_tokens": float(np.max(arr)) if n_chunks else 0.0,
        "chunks_exceeding_512": float(np.sum(exceed)),
        "pct_exceeding_512": (100.0 * float(np.sum(exceed)) / n_chunks) if n_chunks else 0.0,
        "total_tokens": float(total_tok),
        "dropped_tokens": float(total_dropped),
        "global_trunc_pct": (100.0 * total_dropped / total_tok) if total_tok else 0.0,
    }


def select_representative_questions(test_set_path: Path, per_type: int = 4) -> pd.DataFrame:
    """
    Deterministically pick 20 representative questions (4 per legal category
    across the 5 balanced categories in Test Set 2).
    """
    df = pd.read_csv(test_set_path)
    df = df.reset_index().rename(columns={"index": "orig_row_idx"})
    selected_frames: List[pd.DataFrame] = []
    for qtype in sorted(df["type"].unique()):
        sub = df[df["type"] == qtype].reset_index(drop=True)
        # Evenly spaced 4 indices across the 20 questions in each category: [0, 5, 10, 15]
        step = max(1, len(sub) // per_type)
        idxs = [min(len(sub) - 1, i * step) for i in range(per_type)]
        selected_frames.append(sub.iloc[idxs])
    out = pd.concat(selected_frames, ignore_index=True)
    out.insert(0, "question_id", [f"q_{i+1:02d}" for i in range(len(out))])
    return out


def maximal_marginal_relevance(
    query_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    k: int = 5,
    lambda_mult: float = 0.5,
) -> List[int]:
    """
    Standard LangChain-compatible Maximal Marginal Relevance (MMR) using
    cosine similarity over candidate embeddings retrieved from ChromaDB.
    """
    if len(candidate_embeddings) == 0 or k <= 0:
        return []
    k = min(k, len(candidate_embeddings))

    q = query_embedding.astype(np.float64)
    q_norm = np.linalg.norm(q)
    cand = candidate_embeddings.astype(np.float64)
    cand_norms = np.linalg.norm(cand, axis=1)

    sim_to_query = (cand @ q) / np.maximum(1e-12, cand_norms * q_norm)

    # Pairwise cosine similarity among candidates
    normed = cand / np.maximum(1e-12, cand_norms[:, None])
    sim_matrix = normed @ normed.T

    selected: List[int] = [int(np.argmax(sim_to_query))]
    remaining = [i for i in range(len(candidate_embeddings)) if i != selected[0]]

    while len(selected) < k and remaining:
        best_idx = -1
        best_score = -1e18
        for idx in remaining:
            rel = float(sim_to_query[idx])
            div = float(np.max(sim_matrix[idx, selected]))
            score = lambda_mult * rel - (1.0 - lambda_mult) * div
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


def index_collection(
    spec: CollectionSpec,
    chunks: Sequence[ChunkRecord],
    embedder: OriginalAILQAEmbeddings,
    expected_dim: int,
    pilot_db_root: Path,
    rebuild: bool = False,
) -> Dict[str, object]:
    col_dir = pilot_db_root / spec.name
    col_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(col_dir))
    existing_names = [c.name for c in client.list_collections()]

    if spec.name in existing_names and rebuild:
        print(f"  [--rebuild] Deleting existing collection '{spec.name}'...", flush=True)
        client.delete_collection(spec.name)
        existing_names = [c.name for c in client.list_collections()]

    if spec.name in existing_names:
        col = client.get_collection(spec.name)
        existing_count = col.count()
        print(
            f"  [Existing collection detected] '{spec.name}' already has "
            f"{existing_count:,d} / {len(chunks):,d} chunks.",
            flush=True,
        )
    else:
        col = client.create_collection(
            name=spec.name,
            metadata={
                "hnsw:space": "cosine",
                "chunking_configuration": spec.config_key,
                "embedding_model": MODEL_NAME,
            },
        )
        existing_count = 0

    existing_ids = set(col.get(include=[])["ids"]) if existing_count > 0 else set()
    pending = [c for c in chunks if c.chunk_id not in existing_ids]

    failed_chunks: List[str] = []
    inserted_now = 0
    sample_norms: List[float] = []
    t_embed_total = 0.0
    t_insert_total = 0.0
    t_start = time.perf_counter()

    total_pending = len(pending)
    if total_pending == 0:
        print(f"  Collection '{spec.name}' is already complete ({col.count():,d} chunks). Skipping embedding.", flush=True)
    else:
        print(
            f"  Embedding and inserting {total_pending:,d} chunks for '{spec.name}' "
            f"(encode_bs={spec.encode_batch_size}, checkpoint_bs={spec.checkpoint_batch_size})...",
            flush=True,
        )
        for start in range(0, total_pending, spec.checkpoint_batch_size):
            batch = pending[start : start + spec.checkpoint_batch_size]
            batch_texts = [c.text for c in batch]
            batch_ids = [c.chunk_id for c in batch]
            batch_metas = [c.metadata for c in batch]

            try:
                t_e0 = time.perf_counter()
                # Exact original model behavior: no normalization, no custom prefixes
                embs = embedder.model.encode(
                    batch_texts,
                    batch_size=spec.encode_batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=False,
                )
                t_embed_total += time.perf_counter() - t_e0

                embs_np = np.asarray(embs, dtype=np.float32)
                if embs_np.ndim != 2 or embs_np.shape != (len(batch), expected_dim):
                    raise ValueError(
                        f"Embedding shape mismatch: got {embs_np.shape}, "
                        f"expected {(len(batch), expected_dim)}"
                    )
                if not bool(np.all(np.isfinite(embs_np))):
                    raise ValueError("Non-finite values (NaN or Inf) detected in embeddings")

                if len(sample_norms) < 10:
                    sample_norms.append(float(np.linalg.norm(embs_np[0])))

                t_i0 = time.perf_counter()
                col.add(
                    ids=batch_ids,
                    embeddings=embs_np.tolist(),
                    documents=batch_texts,
                    metadatas=batch_metas,
                )
                t_insert_total += time.perf_counter() - t_i0
                inserted_now += len(batch)

                done = start + len(batch)
                elapsed = time.perf_counter() - t_start
                rate = done / elapsed if elapsed > 0 else 0.0
                eta_min = ((total_pending - done) / rate / 60.0) if rate > 0 else 0.0
                if done == total_pending or done % (spec.checkpoint_batch_size * 2) == 0 or total_pending <= 100:
                    print(
                        f"    [{spec.name}] {done:5,d}/{total_pending:5,d} "
                        f"({100.0 * done / total_pending:5.1f}%) | "
                        f"elapsed={elapsed / 60.0:5.1f}m | rate={rate:.2f} chk/s | "
                        f"ETA={eta_min:5.1f}m | RSS={get_process_rss_mb():.0f}MB",
                        flush=True,
                    )
                if done % (spec.checkpoint_batch_size * 4) == 0:
                    gc.collect()
                # Short thermal/OS breather between durable checkpoint batches
                time.sleep(0.5)
            except Exception as exc:
                for c in batch:
                    failed_chunks.append(f"{c.chunk_id}: {exc}")
                print(f"    [ERROR] Batch {start}..{start + len(batch)} failed: {exc}", flush=True)

    wall_time = time.perf_counter() - t_start
    count_before_close = col.count()

    # Explicitly close client to test persistence on disk
    del col
    del client
    gc.collect()

    # Reopen from disk to verify persistence
    reopened_client = chromadb.PersistentClient(path=str(col_dir))
    reopened_col = reopened_client.get_collection(spec.name)
    count_after_reopen = reopened_col.count()
    sample_peek = reopened_col.peek(limit=1)
    reopen_dim = (
        len(sample_peek["embeddings"][0])
        if sample_peek.get("embeddings") is not None and len(sample_peek["embeddings"]) > 0
        else 0
    )
    persistence_ok = (
        count_before_close == len(chunks)
        and count_after_reopen == len(chunks)
        and reopen_dim == expected_dim
    )

    del reopened_col
    del reopened_client
    gc.collect()

    disk_mb = get_dir_size_mb(col_dir)

    return {
        "name": spec.name,
        "config_key": spec.config_key,
        "col_dir": str(col_dir),
        "chunks_created": len(chunks),
        "existing_before_run": existing_count,
        "inserted_this_run": inserted_now,
        "final_count": count_after_reopen,
        "expected_dim": expected_dim,
        "verified_dim": reopen_dim,
        "persistence_ok": persistence_ok,
        "embed_time_sec": t_embed_total,
        "insert_time_sec": t_insert_total,
        "wall_time_sec": wall_time,
        "disk_size_mb": disk_mb,
        "sample_l2_norm_mean": float(np.mean(sample_norms)) if sample_norms else float("nan"),
        "failed_chunks": failed_chunks,
    }


def run_retrieval_smoke_tests(
    spec: CollectionSpec,
    questions_df: pd.DataFrame,
    query_embeddings: np.ndarray,
    pilot_db_root: Path,
    results_dir: Path,
    top_k: int = 5,
    mmr_fetch_k: int = 20,
    mmr_lambda: float = 0.5,
) -> Dict[str, object]:
    col_dir = pilot_db_root / spec.name
    # Fresh PersistentClient open proves persisted disk retrieval
    client = chromadb.PersistentClient(path=str(col_dir))
    col = client.get_collection(spec.name)
    col_count = col.count()
    native_mmr_methods = [m for m in dir(col) if "mmr" in m.lower()]

    cosine_rows: List[Dict[str, object]] = []
    mmr_rows: List[Dict[str, object]] = []

    t_ret_start = time.perf_counter()
    for row_idx, qrow in questions_df.iterrows():
        q_vec = query_embeddings[row_idx]
        q_vec_list = q_vec.tolist()

        # 1. Cosine top-5 query
        res = col.query(
            query_embeddings=[q_vec_list],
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
            cosine_rows.append(
                {
                    "question_id": qrow["question_id"],
                    "orig_row_idx": int(qrow["orig_row_idx"]),
                    "question_type": qrow["type"],
                    "question": qrow["question"],
                    "rank": rank,
                    "chunk_id": cid,
                    "document_id": cmeta["document_id"],
                    "source_filename": cmeta["source_filename"],
                    "document_type": cmeta["document_type"],
                    "chunk_index": int(cmeta["chunk_index"]),
                    "chunk_start": int(cmeta["chunk_start"]),
                    "chunk_end": int(cmeta["chunk_end"]),
                    "cosine_distance": round(float(cdist), 6),
                    "cosine_similarity": round(1.0 - float(cdist), 6),
                    "chunk_text": cdoc,
                }
            )

        # 2. Client-side MMR (fetch_k candidates with embeddings from ChromaDB)
        fk = min(mmr_fetch_k, col_count)
        cand_res = col.query(
            query_embeddings=[q_vec_list],
            n_results=fk,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        c_ids = cand_res["ids"][0]
        c_docs = cand_res["documents"][0]
        c_metas = cand_res["metadatas"][0]
        c_dists = cand_res["distances"][0]
        c_embs = np.asarray(cand_res["embeddings"][0], dtype=np.float32)

        mmr_idxs = maximal_marginal_relevance(
            q_vec, c_embs, k=min(top_k, fk), lambda_mult=mmr_lambda
        )
        for rank, idx in enumerate(mmr_idxs, start=1):
            mmr_rows.append(
                {
                    "question_id": qrow["question_id"],
                    "orig_row_idx": int(qrow["orig_row_idx"]),
                    "question_type": qrow["type"],
                    "question": qrow["question"],
                    "rank": rank,
                    "chunk_id": c_ids[idx],
                    "document_id": c_metas[idx]["document_id"],
                    "source_filename": c_metas[idx]["source_filename"],
                    "document_type": c_metas[idx]["document_type"],
                    "chunk_index": int(c_metas[idx]["chunk_index"]),
                    "chunk_start": int(c_metas[idx]["chunk_start"]),
                    "chunk_end": int(c_metas[idx]["chunk_end"]),
                    "cosine_distance": round(float(c_dists[idx]), 6),
                    "cosine_similarity": round(1.0 - float(c_dists[idx]), 6),
                    "chunk_text": c_docs[idx],
                }
            )

    retrieval_sec = time.perf_counter() - t_ret_start

    results_dir.mkdir(parents=True, exist_ok=True)
    cosine_csv = results_dir / f"retrieval_cosine_{spec.name}.csv"
    mmr_csv = results_dir / f"retrieval_mmr_{spec.name}.csv"

    cos_df = pd.DataFrame(cosine_rows)
    mmr_df = pd.DataFrame(mmr_rows)
    cos_df.to_csv(cosine_csv, index=False, encoding="utf-8")
    mmr_df.to_csv(mmr_csv, index=False, encoding="utf-8")

    # Summary statistics (engineering smoke-test metrics only; not relevance judgments)
    cos_top1 = cos_df[cos_df["rank"] == 1]
    mmr_top1 = mmr_df[mmr_df["rank"] == 1]
    cos_unique_docs_per_q = cos_df.groupby("question_id")["document_id"].nunique().mean()
    mmr_unique_docs_per_q = mmr_df.groupby("question_id")["document_id"].nunique().mean()

    del col
    del client
    gc.collect()

    return {
        "name": spec.name,
        "reopened_count": col_count,
        "native_mmr_supported": bool(native_mmr_methods),
        "retrieval_sec": retrieval_sec,
        "cosine_csv": str(cosine_csv),
        "mmr_csv": str(mmr_csv),
        "cosine_rows": len(cos_df),
        "mmr_rows": len(mmr_df),
        "cosine_top1_mean_dist": float(cos_top1["cosine_distance"].mean()),
        "cosine_top5_mean_dist": float(cos_df["cosine_distance"].mean()),
        "mmr_top5_mean_dist": float(mmr_df["cosine_distance"].mean()),
        "cosine_mean_unique_docs_in_top5": float(cos_unique_docs_per_q),
        "mmr_mean_unique_docs_in_top5": float(mmr_unique_docs_per_q),
        "cosine_doc_type_counts": cos_df["document_type"].value_counts().to_dict(),
        "mmr_doc_type_counts": mmr_df["document_type"].value_counts().to_dict(),
        "sample_top1_q1": {
            "question": str(cos_top1.iloc[0]["question"])[:140],
            "doc_id": str(cos_top1.iloc[0]["document_id"]),
            "doc_type": str(cos_top1.iloc[0]["document_type"]),
            "dist": float(cos_top1.iloc[0]["cosine_distance"]),
        },
    }


def run_pilot_pipeline(
    repo_root: Path,
    selected_collections: Sequence[str] | None = None,
    rebuild: bool = False,
    num_threads: int = 6,
) -> str:
    t_pipeline_start = time.perf_counter()

    # Thermal & UI responsiveness safeguards for long CPU-only runs
    torch.set_num_threads(max(1, num_threads))
    cpu_proc = psutil.Process(os.getpid())
    try:
        if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
            cpu_proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass

    hf_home = os.environ.get("HF_HOME", "<unset>")
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "<unset>")
    if not str(hf_home).upper().startswith("D:\\"):
        raise RuntimeError(f"HF_HOME must be on D: drive (got {hf_home})")

    corpus_dir = repo_root / "Dataset_For_Context"
    test_set_path = repo_root / "Test Set 2" / "test_questions_100.csv"
    repro_root = repo_root / "reproduction"
    pilot_db_root = repro_root / "vector_db" / "pilot"
    results_dir = repro_root / "results" / "pilot"
    report_path = repro_root / "logs" / "pilot_indexing_report.txt"

    rss_start = get_process_rss_mb()
    cpu_times_start = cpu_proc.cpu_times()

    print("=" * 90, flush=True)
    print("AILQA REPRODUCTION — TASK 5: PILOT CHROMADB INDEXING & VALIDATION", flush=True)
    print(f"CPU safety limits: torch_threads={torch.get_num_threads()} | priority=BELOW_NORMAL", flush=True)
    print("=" * 90, flush=True)

    # 1. Select exact same 45 representative documents as Task 4
    pilot_docs, _ = select_stratified_sample(corpus_dir, sc_count=15, article_count=15)
    print(f"Loaded {len(pilot_docs)} pilot documents (15 statutes, 15 SC judgments, 15 legal articles).", flush=True)

    # Audit duplicate relationships (without deleting anything)
    within_pilot_dups, pilot_to_corpus_dups = audit_pilot_duplicates(pilot_docs, corpus_dir)

    # 2. Load Mixedbread model ONCE (float32, CPU, local cache only, unnormalized)
    t_load0 = time.perf_counter()
    embedder = OriginalAILQAEmbeddings(
        model_name=MODEL_NAME,
        device="cpu",
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    model_load_sec = time.perf_counter() - t_load0
    expected_dim = (
        embedder.model.get_embedding_dimension()
        if hasattr(embedder.model, "get_embedding_dimension")
        else embedder.model.get_sentence_embedding_dimension()
    )
    rss_after_load = get_process_rss_mb()
    print(
        f"Loaded {MODEL_NAME} on {embedder.model.device} (dtype={next(embedder.model.parameters()).dtype}, "
        f"dim={expected_dim}) in {model_load_sec:.2f}s | RSS={rss_after_load:.1f} MB",
        flush=True,
    )

    # Load tokenizer for exact truncation stats
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    tokenizer.model_max_length = 10_000_000

    # 3. Embed 20 representative Test Set 2 questions once using exact same model
    questions_df = select_representative_questions(test_set_path, per_type=4)
    results_dir.mkdir(parents=True, exist_ok=True)
    q_cache_path = results_dir / "pilot_query_embeddings.npy"
    t_q0 = time.perf_counter()
    if q_cache_path.is_file() and not rebuild:
        query_embs_np = np.load(q_cache_path)
        query_embed_sec = time.perf_counter() - t_q0
        print(
            f"Loaded cached {len(questions_df)} Test Set 2 query embeddings from {q_cache_path} "
            f"(shape={query_embs_np.shape}).",
            flush=True,
        )
    else:
        q_vecs = [embedder.embed_query(q.strip()) for q in questions_df["question"]]
        query_embed_sec = time.perf_counter() - t_q0
        query_embs_np = np.asarray(q_vecs, dtype=np.float32)
        np.save(q_cache_path, query_embs_np)
        print(
            f"Embedded {len(questions_df)} Test Set 2 smoke-test questions in {query_embed_sec:.2f}s "
            f"(shape={query_embs_np.shape}, all_finite=True).",
            flush=True,
        )
    assert query_embs_np.shape == (len(questions_df), expected_dim)
    assert bool(np.all(np.isfinite(query_embs_np)))

    # 4. Build, validate, persist, and smoke-test each collection
    specs = get_collection_specs()
    if selected_collections:
        specs = [s for s in specs if s.name in selected_collections]

    collection_summaries: List[Tuple[CollectionSpec, Dict[str, object], Dict[str, float], List[str], Dict[str, object]]] = []
    peak_rss_mb = rss_after_load

    for spec in specs:
        print("\n" + "-" * 90, flush=True)
        print(f"COLLECTION: {spec.name} ({spec.description})", flush=True)
        print("-" * 90, flush=True)

        chunks, failed_docs = build_chunks_for_spec(pilot_docs, spec)
        trunc_stats = compute_token_truncation_stats(chunks, tokenizer)
        print(
            f"  Chunking complete: {len(chunks):,d} chunks | "
            f">512 tok={int(trunc_stats['chunks_exceeding_512']):,d} ({trunc_stats['pct_exceeding_512']:.2f}%) | "
            f"global_trunc={trunc_stats['global_trunc_pct']:.2f}%",
            flush=True,
        )

        idx_info = index_collection(
            spec=spec,
            chunks=chunks,
            embedder=embedder,
            expected_dim=expected_dim,
            pilot_db_root=pilot_db_root,
            rebuild=rebuild,
        )
        peak_rss_mb = max(peak_rss_mb, get_process_rss_mb())

        ret_info = run_retrieval_smoke_tests(
            spec=spec,
            questions_df=questions_df,
            query_embeddings=query_embs_np,
            pilot_db_root=pilot_db_root,
            results_dir=results_dir,
            top_k=5,
            mmr_fetch_k=20,
            mmr_lambda=0.5,
        )
        peak_rss_mb = max(peak_rss_mb, get_process_rss_mb())
        collection_summaries.append((spec, idx_info, trunc_stats, failed_docs, ret_info))
        print(
            f"  [DONE] '{spec.name}': count={idx_info['final_count']:,d}, "
            f"persistence_ok={idx_info['persistence_ok']}, disk={idx_info['disk_size_mb']:.2f} MB, "
            f"retrieval CSVs saved.",
            flush=True,
        )

    total_wall_sec = time.perf_counter() - t_pipeline_start
    cpu_times_end = cpu_proc.cpu_times()
    cpu_user_sec = cpu_times_end.user - cpu_times_start.user
    cpu_sys_sec = cpu_times_end.system - cpu_times_start.system
    rss_end = get_process_rss_mb()

    # 5. Write comprehensive report
    lines: List[str] = []
    w = lines.append
    w("=" * 96)
    w("AILQA REPRODUCTION — TASK 5: PILOT CHROMADB INDEXING & RETRIEVAL VALIDATION REPORT")
    w("=" * 96)
    w(f"Timestamp (local)        : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"ChromaDB version         : {chromadb.__version__}")
    w(f"PyTorch version          : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    w(f"CPU threads (PyTorch)    : {torch.get_num_threads()}")
    w(f"Embedding model          : {MODEL_NAME}")
    w(f"Model device / dtype     : {embedder.model.device} / {next(embedder.model.parameters()).dtype}")
    w(f"Normalization / prefixes : Disabled (faithful to original notebook)")
    w(f"Model loading time       : {model_load_sec:.3f} s")
    w(f"HF_HOME / HF_HUB_CACHE   : {hf_home} | {hf_hub_cache}")
    w(f"Pilot DB root (D:)       : {pilot_db_root}")
    w(f"Total pipeline wall time : {total_wall_sec:.2f} s ({total_wall_sec / 60.0:.2f} min)")
    w(f"Process CPU time         : user={cpu_user_sec:.1f} s | system={cpu_sys_sec:.1f} s")
    w(
        f"Process Memory (RSS)     : start={rss_start:.1f} MB | after_load={rss_after_load:.1f} MB | "
        f"peak={peak_rss_mb:.1f} MB | end={rss_end:.1f} MB"
    )
    w("")

    w("-" * 96)
    w("1. PILOT DATASET SUMMARY (EXACT 45 TASK 4 DOCUMENTS)")
    w("-" * 96)
    by_cat: Dict[str, List[SampleDoc]] = defaultdict(list)
    for d in pilot_docs:
        by_cat[d.category].append(d)
    for cat, docs in by_cat.items():
        w(
            f"  {cat:28s} : {len(docs):2d} docs | "
            f"total_chars={sum(d.char_len for d in docs):9,d} | "
            f"sample={docs[0].filename}..{docs[-1].filename}"
        )
    w(f"  Total pilot documents        : {len(pilot_docs)} docs ({sum(d.char_len for d in pilot_docs):,d} chars)")
    w(f"  Exact duplicates within pilot: {len(within_pilot_dups)} groups (none removed)")
    w(f"  Pilot docs with corpus dups  : {len(pilot_to_corpus_dups)} files (none removed)")
    for pf, clist in sorted(pilot_to_corpus_dups.items()):
        w(f"    - {pf} shares exact SHA-256 hash with corpus files: {clist}")
    w("")

    w("-" * 96)
    w("2. CHROMADB COLLECTIONS SUMMARY & PERSISTENCE VERIFICATION")
    w("-" * 96)
    hdr = (
        f"{'Collection':<24} | {'Chunks':>7} | {'CountOK':>7} | {'Dim':>4} | "
        f"{'DiskMB':>7} | {'EmbedMin':>8} | {'WallMin':>7} | {'>512%':>6} | {'Trunc%':>6}"
    )
    w(hdr)
    w("-" * len(hdr))
    for spec, idx_info, trunc_stats, failed_docs, ret_info in collection_summaries:
        w(
            f"{spec.name:<24} | {idx_info['chunks_created']:7,d} | "
            f"{str(idx_info['persistence_ok']):>7} | {idx_info['verified_dim']:4d} | "
            f"{idx_info['disk_size_mb']:7.2f} | {idx_info['embed_time_sec'] / 60.0:8.2f} | "
            f"{idx_info['wall_time_sec'] / 60.0:7.2f} | {trunc_stats['pct_exceeding_512']:5.2f}% | "
            f"{trunc_stats['global_trunc_pct']:5.2f}%"
        )

    for spec, idx_info, trunc_stats, failed_docs, ret_info in collection_summaries:
        w(f"\n  [{spec.name}]")
        w(f"    Configuration            : {spec.description}")
        w(f"    Separator behavior       : {spec.separator_behavior}")
        w(f"    Storage directory        : {idx_info['col_dir']}")
        w(f"    Documents processed      : {len(pilot_docs) - len(failed_docs)} / {len(pilot_docs)}")
        w(f"    Chunks created           : {idx_info['chunks_created']:,d}")
        w(
            f"    Embeddings inserted      : {idx_info['inserted_this_run']:,d} this run "
            f"(pre-existing: {idx_info['existing_before_run']:,d}; final count: {idx_info['final_count']:,d})"
        )
        w(f"    Verified embedding dim   : {idx_info['verified_dim']} (expected {idx_info['expected_dim']})")
        w(f"    Sample L2 norm (unnorm.) : {idx_info['sample_l2_norm_mean']:.4f}")
        w(f"    Persistence close/reopen : {'PASSED' if idx_info['persistence_ok'] else 'FAILED'}")
        w(
            f"    Timing                   : embed={idx_info['embed_time_sec']:.2f}s | "
            f"chroma_add={idx_info['insert_time_sec']:.2f}s | wall={idx_info['wall_time_sec']:.2f}s"
        )
        w(f"    Database storage size    : {idx_info['disk_size_mb']:.2f} MB")
        w(
            f"    Failed docs / chunks     : {len(failed_docs)} docs / "
            f"{len(idx_info['failed_chunks'])} chunks"
        )
        w(
            f"    Token truncation stats   : mean={trunc_stats['mean_tokens']:.1f} tok | "
            f"median={trunc_stats['median_tokens']:.1f} tok | max={int(trunc_stats['max_tokens']):,d} tok | "
            f">512={int(trunc_stats['chunks_exceeding_512']):,d} ({trunc_stats['pct_exceeding_512']:.2f}%) | "
            f"content_truncated={trunc_stats['global_trunc_pct']:.2f}%"
        )

    w("")
    w("-" * 96)
    w("3. RETRIEVAL SMOKE TESTS (20 STRATIFIED TEST SET 2 QUESTIONS — REOPENED FROM DISK)")
    w("-" * 96)
    w(f"  Question source          : {test_set_path}")
    w(f"  Questions selected       : {len(questions_df)} (4 per category: {questions_df['type'].value_counts().to_dict()})")
    w(f"  Query embedding time     : {query_embed_sec:.2f} s")
    w(
        f"  ChromaDB native MMR      : Not built into ChromaDB {chromadb.__version__} Collection API; "
        "evaluated via client-side MMR (fetch_k=20, top_k=5, lambda=0.5) over persisted Chroma embeddings."
    )
    w("")
    for spec, idx_info, trunc_stats, failed_docs, ret_info in collection_summaries:
        w(f"  [{spec.name}]")
        w(f"    Reopened count           : {ret_info['reopened_count']:,d}")
        w(f"    Retrieval time (20 q)    : {ret_info['retrieval_sec']:.3f} s (cosine + MMR)")
        w(f"    Cosine results CSV       : {ret_info['cosine_csv']} ({ret_info['cosine_rows']} rows)")
        w(f"    MMR results CSV          : {ret_info['mmr_csv']} ({ret_info['mmr_rows']} rows)")
        w(
            f"    Mean cosine distance     : top-1={ret_info['cosine_top1_mean_dist']:.4f} | "
            f"top-5={ret_info['cosine_top5_mean_dist']:.4f} | MMR top-5={ret_info['mmr_top5_mean_dist']:.4f}"
        )
        w(
            f"    Mean unique docs / top-5 : cosine={ret_info['cosine_mean_unique_docs_in_top5']:.2f} | "
            f"MMR={ret_info['mmr_mean_unique_docs_in_top5']:.2f}"
        )
        w(f"    Top-5 doc types (cosine) : {ret_info['cosine_doc_type_counts']}")
        w(f"    Top-5 doc types (MMR)    : {ret_info['mmr_doc_type_counts']}")
        s1 = ret_info["sample_top1_q1"]
        w(
            f"    Sample Q1 top-1 hit      : {s1['doc_id']} ({s1['doc_type']}) | "
            f"cosine_dist={s1['dist']:.4f}"
        )

    w("")
    w("-" * 96)
    w("4. EVALUATION SCOPE & LIMITATIONS NOTE")
    w("-" * 96)
    w("  - This pilot validates end-to-end engineering correctness (chunking, embedding, validation,")
    w("    ChromaDB disk persistence, cosine retrieval, and MMR retrieval) on 45 documents.")
    w("  - Cosine distances and similarity scores are NOT relevance judgments and do NOT establish")
    w("    that any chunking configuration improves retrieval or QA accuracy.")
    w("  - No LLM generation was performed, and the full 7,221-document corpus was not indexed.")
    w("=" * 96)

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nPilot report written to: {report_path}", flush=True)
    return report_text


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build and validate AILQA pilot ChromaDB collections.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help="Path to the AILQA repository root.",
    )
    parser.add_argument(
        "--collections",
        nargs="+",
        choices=["ailqa_pilot_original_a", "ailqa_pilot_original_b", "ailqa_pilot_exp_d"],
        default=None,
        help="Optional subset of collections to build/validate.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Explicitly delete and rebuild existing collections (default: safe resume/skip).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=6,
        help="PyTorch CPU thread limit (default: 6 to keep system responsive and cool).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pilot_pipeline(
        repo_root=args.repo_root,
        selected_collections=args.collections,
        rebuild=args.rebuild,
        num_threads=args.num_threads,
    )
