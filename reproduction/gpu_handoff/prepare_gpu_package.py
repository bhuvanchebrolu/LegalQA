"""
Prepare a self-contained, lossless GPU embedding input ZIP (`ailqa_gpu_input.zip`)
from the AILQA corpus using Experimental D chunking (1500/150).

Reuses:
  - classify_document from reproduction/src/corpus_audit.py
  - recursive_character_split from reproduction/src/chunking_analysis.py
  - locate_chunk_spans from reproduction/src/pilot_indexing.py

Preserves ALL source documents (including exact duplicates), exact chunk text,
deterministic unique chunk IDs, pinned model revision from local HF cache, and
SHA-256 checksums for every input file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HANDOFF_DIR = Path(__file__).resolve().parent
REPRO_DIR = HANDOFF_DIR.parent
SRC_DIR = REPRO_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from chunking_analysis import recursive_character_split  # noqa: E402
from corpus_audit import classify_document  # noqa: E402
from pilot_indexing import locate_chunk_spans  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def detect_local_model_revision(model_name: str, fallback: str) -> str:
    hf_hub = os.environ.get("HF_HUB_CACHE")
    hf_home = os.environ.get("HF_HOME")
    hub_root = Path(hf_hub) if hf_hub else (Path(hf_home) / "hub" if hf_home else None)
    if hub_root is not None:
        ref_file = hub_root / ("models--" + model_name.replace("/", "--")) / "refs" / "main"
        if ref_file.is_file():
            rev = ref_file.read_text(encoding="utf-8").strip()
            if rev:
                return rev
    return fallback


def prepare_package(
    corpus_dir: Path,
    config_path: Path,
    output_zip: Path,
    max_docs: Optional[int] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    chunk_cfg = cfg["chunking_configuration"]
    chunk_size = int(chunk_cfg["chunk_size"])
    chunk_overlap = int(chunk_cfg["chunk_overlap"])
    separators = tuple(chunk_cfg["separators"])
    config_key = str(chunk_cfg["name"])

    model_name = str(cfg["model_name"])
    model_revision = detect_local_model_revision(model_name, str(cfg["model_revision"]))
    cfg["model_revision"] = model_revision

    txt_files = sorted(
        p for p in corpus_dir.rglob("*.txt") if p.is_file()
    )
    if max_docs is not None:
        txt_files = txt_files[:max_docs]
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {corpus_dir}")

    stage_dir = output_zip.parent / f".staging_{output_zip.stem}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    chunks_jsonl = stage_dir / "chunks.jsonl"

    seen_doc_hashes: Dict[str, str] = {}
    duplicate_doc_count = 0
    doc_type_counts: Counter = Counter()
    total_chunks = 0
    unique_chunk_ids = set()

    with open(chunks_jsonl, "w", encoding="utf-8", newline="\n") as out_f:
        for path in txt_files:
            raw_bytes = path.read_bytes()
            doc_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            is_duplicate_source = doc_sha256 in seen_doc_hashes
            duplicate_of = seen_doc_hashes.get(doc_sha256)
            if is_duplicate_source:
                duplicate_doc_count += 1
            else:
                seen_doc_hashes[doc_sha256] = path.name

            text = raw_bytes.decode("utf-8", errors="replace").strip()
            doc_type, _ = classify_document(text)
            doc_type_counts[doc_type] += 1
            doc_id = path.stem

            chunks = recursive_character_split(
                text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=separators,
            )
            spans = locate_chunk_spans(text, chunks)

            for idx, (chunk_text, (c_start, c_end)) in enumerate(zip(chunks, spans)):
                chunk_id = f"{doc_id}__chunk_{idx:05d}"
                if chunk_id in unique_chunk_ids:
                    raise RuntimeError(f"Duplicate chunk_id generated: {chunk_id}")
                unique_chunk_ids.add(chunk_id)

                rec = {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "document_id": doc_id,
                        "source_filename": path.name,
                        "document_type": doc_type,
                        "chunk_index": int(idx),
                        "chunk_start": int(c_start),
                        "chunk_end": int(c_end),
                        "chunking_configuration": config_key,
                        "source_sha256": doc_sha256,
                        "is_duplicate_source": is_duplicate_source,
                        "duplicate_of": duplicate_of or "",
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_chunks += 1

    # Write package config & manifests
    emb_cfg_staged = stage_dir / "embedding_config.json"
    emb_cfg_staged.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model_manifest = {
        "model_name": model_name,
        "model_revision": model_revision,
        "embedding_dimension": int(cfg["embedding_dimension"]),
        "max_seq_length": int(cfg["max_seq_length"]),
        "output_dtype": str(cfg["output_dtype"]),
        "normalize_embeddings": bool(cfg["normalize_embeddings"]),
        "query_prefix": cfg["query_prefix"],
        "document_prefix": cfg["document_prefix"],
    }
    model_manifest_path = stage_dir / "model_manifest.json"
    model_manifest_path.write_text(json.dumps(model_manifest, indent=2), encoding="utf-8")

    chunks_sha = sha256_file(chunks_jsonl)
    emb_cfg_sha = sha256_file(emb_cfg_staged)
    model_manifest_sha = sha256_file(model_manifest_path)

    input_manifest = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_source": str(corpus_dir.name),
        "total_source_documents": len(txt_files),
        "unique_source_document_hashes": len(seen_doc_hashes),
        "duplicate_source_document_count": duplicate_doc_count,
        "preserve_duplicate_documents": True,
        "document_type_counts": dict(doc_type_counts),
        "total_chunks": total_chunks,
        "unique_chunk_ids": len(unique_chunk_ids),
        "chunking_configuration": chunk_cfg,
        "model_name": model_name,
        "model_revision": model_revision,
        "expected_embedding_dimension": int(cfg["embedding_dimension"]),
        "expected_dtype": str(cfg["output_dtype"]),
        "normalize_embeddings": bool(cfg["normalize_embeddings"]),
        "query_prefix": cfg["query_prefix"],
        "document_prefix": cfg["document_prefix"],
        "file_checksums_sha256": {
            "chunks.jsonl": chunks_sha,
            "embedding_config.json": emb_cfg_sha,
            "model_manifest.json": model_manifest_sha,
        },
        "chunk_id_mapping_file": "chunks.jsonl",
    }
    input_manifest_path = stage_dir / "input_manifest.json"
    input_manifest_path.write_text(json.dumps(input_manifest, indent=2), encoding="utf-8")

    # Assemble portable ZIP (DEFLATED compression)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    runner_src = HANDOFF_DIR / "gpu_embed_runner.py"
    req_src = HANDOFF_DIR / "requirements_gpu.txt"
    readme_src = HANDOFF_DIR / "README_FOR_FRIEND.md"

    files_to_zip: List[tuple[Path, str]] = [
        (chunks_jsonl, "chunks.jsonl"),
        (emb_cfg_staged, "embedding_config.json"),
        (model_manifest_path, "model_manifest.json"),
        (input_manifest_path, "input_manifest.json"),
    ]
    for extra_path, arcname in [
        (runner_src, "gpu_embed_runner.py"),
        (req_src, "requirements_gpu.txt"),
        (readme_src, "README_FOR_FRIEND.md"),
    ]:
        if extra_path.is_file():
            files_to_zip.append((extra_path, arcname))

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src_p, arcname in files_to_zip:
            zf.write(src_p, arcname=arcname)

    zip_sha = sha256_file(output_zip)
    zip_size_mb = output_zip.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - t0

    # Clean up staging files
    for p in stage_dir.iterdir():
        p.unlink()
    stage_dir.rmdir()

    return {
        "output_zip": str(output_zip),
        "zip_size_mb": round(zip_size_mb, 2),
        "zip_sha256": zip_sha,
        "chunks_jsonl_sha256": chunks_sha,
        "total_source_documents": len(txt_files),
        "duplicate_source_document_count": duplicate_doc_count,
        "total_chunks": total_chunks,
        "unique_chunk_ids": len(unique_chunk_ids),
        "model_revision": model_revision,
        "elapsed_sec": round(elapsed, 2),
    }


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build ailqa_gpu_input.zip for GPU embedding handoff.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=default_repo / "Dataset_For_Context",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=HANDOFF_DIR / "config" / "embedding_config.json",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=HANDOFF_DIR / "friend_package" / "ailqa_gpu_input.zip",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional document cap for small test packages.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = prepare_package(
        corpus_dir=args.corpus_dir,
        config_path=args.config,
        output_zip=args.output_zip,
        max_docs=args.max_docs,
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
