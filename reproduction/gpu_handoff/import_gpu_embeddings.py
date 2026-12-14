"""
Safe CPU-side importer: validates `ailqa_gpu_output.zip` against `ailqa_gpu_input.zip`
and streams verified float32 embeddings shard-by-shard into a persistent ChromaDB
collection under `reproduction/vector_db/full_corpus/`.

Zero CUDA/GPU dependencies. Never modifies or overwrites pilot collections.
Never relies on positional ordering: looks up exact chunk text and metadata by
`chunk_id`. Supports `--validate-only` and safe resumption without duplicate inserts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import chromadb
import numpy as np

HANDOFF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HANDOFF_DIR))
from validate_embedding_package import validate_package  # noqa: E402


def import_embeddings_to_chroma(
    input_zip: Path,
    output_zip: Path,
    config_path: Path,
    chroma_root: Path,
    collection_name: str | None = None,
    insert_batch_size: int = 512,
    validate_only: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()

    # 1. Strict pre-import validation
    val_res = validate_package(input_zip, output_zip, config_path)
    if not val_res.is_valid:
        raise RuntimeError(
            f"Package validation FAILED ({len(val_res.errors)} errors): {val_res.errors[:5]}"
        )

    if validate_only:
        return {
            "mode": "validate_only",
            "valid": True,
            "expected_chunks": val_res.expected_chunks,
            "observed_chunks": val_res.observed_chunks,
            "num_shards": val_res.num_shards,
        }

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    col_name = collection_name or str(cfg["chroma_collection_name"])
    exp_dim = int(cfg["embedding_dimension"])
    model_name = str(cfg["model_name"])
    model_rev = str(cfg["model_revision"])

    # Guard against accidentally writing into pilot directory
    if "pilot" in str(chroma_root).lower():
        raise ValueError(f"Refusing to import full-corpus embeddings into pilot path: {chroma_root}")

    col_dir = chroma_root / col_name
    col_dir.mkdir(parents=True, exist_ok=True)

    # Load exact chunk_id -> (text, metadata) map from input ZIP (keyed by chunk_id, never positional)
    chunk_lookup: Dict[str, tuple[str, Dict[str, object]]] = {}
    with zipfile.ZipFile(input_zip, "r") as z_in:
        with z_in.open("chunks.jsonl", "r") as f_in:
            for raw_line in f_in:
                rec = json.loads(raw_line.decode("utf-8"))
                cid = str(rec["chunk_id"])
                meta = dict(rec["metadata"])
                # Ensure Chroma-safe scalar metadata types
                clean_meta = {
                    "document_id": str(meta["document_id"]),
                    "source_filename": str(meta["source_filename"]),
                    "document_type": str(meta["document_type"]),
                    "chunk_index": int(meta["chunk_index"]),
                    "chunk_start": int(meta["chunk_start"]),
                    "chunk_end": int(meta["chunk_end"]),
                    "chunking_configuration": str(meta["chunking_configuration"]),
                }
                chunk_lookup[cid] = (str(rec["text"]), clean_meta)

    client = chromadb.PersistentClient(path=str(col_dir))
    existing_names = [c.name for c in client.list_collections()]
    if col_name in existing_names:
        col = client.get_collection(col_name)
        existing_ids = set(col.get(include=[])["ids"]) if col.count() > 0 else set()
    else:
        col = client.create_collection(
            name=col_name,
            metadata={
                "hnsw:space": str(cfg.get("distance_metric", "cosine")),
                "embedding_model": model_name,
                "model_revision": model_rev,
                "chunking_configuration": str(cfg["chunking_configuration"]["name"]),
            },
        )
        existing_ids = set()

    inserted_now = 0
    skipped_existing = 0

    # Stream shard-by-shard from output ZIP so RAM stays low
    with zipfile.ZipFile(output_zip, "r") as z_out:
        out_manifest = json.loads(z_out.read("embedding_manifest.json").decode("utf-8"))
        for shard in out_manifest["shards"]:
            emb_bytes = z_out.read(shard["embeddings_file"])
            cid_bytes = z_out.read(shard["chunk_ids_file"])
            arr = np.load(io.BytesIO(emb_bytes), allow_pickle=False)
            crows = list(csv.DictReader(io.StringIO(cid_bytes.decode("utf-8"))))

            batch_ids: List[str] = []
            batch_embs: List[List[float]] = []
            batch_docs: List[str] = []
            batch_metas: List[Dict[str, object]] = []

            for row_i, crow in enumerate(crows):
                cid = crow["chunk_id"]
                if cid in existing_ids:
                    skipped_existing += 1
                    continue
                text, meta = chunk_lookup[cid]
                batch_ids.append(cid)
                batch_embs.append(arr[row_i].tolist())
                batch_docs.append(text)
                batch_metas.append(meta)
                existing_ids.add(cid)

                if len(batch_ids) >= insert_batch_size:
                    col.add(
                        ids=batch_ids,
                        embeddings=batch_embs,
                        documents=batch_docs,
                        metadatas=batch_metas,
                    )
                    inserted_now += len(batch_ids)
                    batch_ids, batch_embs, batch_docs, batch_metas = [], [], [], []

            if batch_ids:
                col.add(
                    ids=batch_ids,
                    embeddings=batch_embs,
                    documents=batch_docs,
                    metadatas=batch_metas,
                )
                inserted_now += len(batch_ids)

            del arr
            gc.collect()

    count_before_close = col.count()
    del col
    del client
    gc.collect()

    # Reopen with fresh PersistentClient to prove disk persistence
    reopened_client = chromadb.PersistentClient(path=str(col_dir))
    reopened_col = reopened_client.get_collection(col_name)
    count_after_reopen = reopened_col.count()
    peek = reopened_col.peek(limit=1)
    verified_dim = (
        len(peek["embeddings"][0])
        if peek.get("embeddings") is not None and len(peek["embeddings"]) > 0
        else 0
    )
    del reopened_col
    del reopened_client
    gc.collect()

    persistence_ok = (
        count_before_close == val_res.expected_chunks
        and count_after_reopen == val_res.expected_chunks
        and verified_dim == exp_dim
    )
    if not persistence_ok:
        raise RuntimeError(
            f"Persistence verification failed: before={count_before_close}, "
            f"after={count_after_reopen}, expected={val_res.expected_chunks}, dim={verified_dim}"
        )

    return {
        "mode": "import",
        "collection_name": col_name,
        "collection_dir": str(col_dir),
        "expected_chunks": val_res.expected_chunks,
        "inserted_this_run": inserted_now,
        "skipped_existing": skipped_existing,
        "final_count": count_after_reopen,
        "verified_dim": verified_dim,
        "persistence_ok": persistence_ok,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    repro_dir = HANDOFF_DIR.parent
    parser = argparse.ArgumentParser(description="Validate and import GPU embeddings into CPU ChromaDB.")
    parser.add_argument("--input-zip", type=Path, default=HANDOFF_DIR / "friend_package" / "ailqa_gpu_input.zip")
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HANDOFF_DIR / "config" / "embedding_config.json")
    parser.add_argument("--chroma-root", type=Path, default=repro_dir / "vector_db" / "full_corpus")
    parser.add_argument("--collection-name", type=str, default=None)
    parser.add_argument("--insert-batch-size", type=int, default=512)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = import_embeddings_to_chroma(
        input_zip=args.input_zip,
        output_zip=args.output_zip,
        config_path=args.config,
        chroma_root=args.chroma_root,
        collection_name=args.collection_name,
        insert_batch_size=args.insert_batch_size,
        validate_only=args.validate_only,
    )
    print(json.dumps(summary, indent=2))
