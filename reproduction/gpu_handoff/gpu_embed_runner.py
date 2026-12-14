"""
Portable GPU Embedding Runner for AILQA (`ailqa_gpu_input.zip` -> `ailqa_gpu_output.zip`).

Runs on any Windows or Linux machine with CUDA GPU (or CPU fallback).
Does NOT require ChromaDB or pandas.

Features:
  - Verifies input `chunks.jsonl` SHA-256 checksum against `input_manifest.json`.
  - Loads exact pinned `mixedbread-ai/mxbai-embed-large-v1` revision.
  - Preserves exact original embedding behavior: float32 output, no normalization,
    no query/document prefixes.
  - Automatic CUDA OOM batch-size backoff.
  - Atomic sharded checkpoints (`embeddings_shard_XXXXX.npy` + `chunk_ids_shard_XXXXX.csv`)
    for safe interruption and resumption.
  - Explicit 1024-dim and finiteness validation on every shard; logs failures to
    `failed_chunk_ids.csv` (never silently skips).
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_npy(target: Path, arr: np.ndarray) -> None:
    tmp = target.with_suffix(".tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, target)


def atomic_write_csv(target: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    tmp = target.with_suffix(".tmp.csv")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, target)


def encode_with_oom_backoff(
    model: SentenceTransformer,
    texts: Sequence[str],
    batch_size: int,
    use_cuda: bool,
) -> Tuple[np.ndarray, int]:
    cur_bs = max(1, batch_size)
    while True:
        try:
            with torch.inference_mode():
                embs = model.encode(
                    list(texts),
                    batch_size=cur_bs,
                    show_progress_bar=False,
                    normalize_embeddings=False,
                    convert_to_numpy=True,
                )
            return np.asarray(embs, dtype=np.float32), cur_bs
        except RuntimeError as exc:
            msg = str(exc).lower()
            if use_cuda and ("out of memory" in msg or "cuda error" in msg) and cur_bs > 1:
                new_bs = max(1, cur_bs // 2)
                print(f"[OOM] CUDA OOM at batch_size={cur_bs}; reducing to {new_bs}...", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
                cur_bs = new_bs
            else:
                raise


def run_gpu_embedding(
    input_zip: Path,
    output_zip: Path,
    work_dir: Path,
    batch_size: int = 32,
    shard_size: int = 2048,
    device_arg: str = "auto",
    resume: bool = True,
    benchmark_n: Optional[int] = None,
    local_files_only: bool = False,
) -> Dict[str, object]:
    t_start = time.perf_counter()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        log_lines.append(line)
        print(line, flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = work_dir / "input_extracted"
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract and verify input ZIP
    if extract_dir.exists() and not resume:
        shutil.rmtree(extract_dir)
    if not (extract_dir / "input_manifest.json").is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_zip, "r") as zf:
            zf.extractall(extract_dir)

    input_manifest = json.loads((extract_dir / "input_manifest.json").read_text(encoding="utf-8"))
    emb_config = json.loads((extract_dir / "embedding_config.json").read_text(encoding="utf-8"))

    chunks_jsonl = extract_dir / "chunks.jsonl"
    observed_chunks_sha = sha256_file(chunks_jsonl)
    expected_chunks_sha = input_manifest["file_checksums_sha256"]["chunks.jsonl"]
    if observed_chunks_sha != expected_chunks_sha:
        raise RuntimeError(
            f"Input chunks.jsonl SHA-256 mismatch! expected={expected_chunks_sha}, got={observed_chunks_sha}"
        )

    model_name = str(emb_config["model_name"])
    model_revision = str(emb_config["model_revision"])
    expected_dim = int(emb_config["embedding_dimension"])
    expected_dtype = str(emb_config["output_dtype"])
    normalize_flag = bool(emb_config["normalize_embeddings"])
    if normalize_flag:
        raise RuntimeError("normalize_embeddings must be False for faithful AILQA reproduction.")

    # 2. Device detection
    cuda_available = torch.cuda.is_available()
    if device_arg == "auto":
        device = "cuda" if cuda_available else "cpu"
    else:
        device = device_arg
    use_cuda = device.startswith("cuda")
    gpu_name = torch.cuda.get_device_name(0) if (use_cuda and cuda_available) else "CPU-only"
    cuda_ver = torch.version.cuda if (use_cuda and cuda_available) else "N/A"

    log(f"Input ZIP: {input_zip} (chunks.jsonl SHA-256 verified)")
    log(f"Model: {model_name} @ revision={model_revision}")
    log(f"Device: {device} | GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {cuda_ver}")

    # 3. Load model at exact pinned revision
    t_load0 = time.perf_counter()
    model = SentenceTransformer(
        model_name,
        revision=model_revision,
        device=device,
        local_files_only=local_files_only,
        model_kwargs={"dtype": torch.float32},
    )
    load_sec = time.perf_counter() - t_load0
    obs_dim = (
        model.get_embedding_dimension()
        if hasattr(model, "get_embedding_dimension")
        else model.get_sentence_embedding_dimension()
    )
    if obs_dim != expected_dim:
        raise RuntimeError(f"Model dimension mismatch: expected {expected_dim}, got {obs_dim}")
    log(f"Model loaded in {load_sec:.2f}s | dim={obs_dim} | max_seq_len={model.max_seq_length}")

    # 4. Scan input chunks
    all_items: List[Tuple[str, str]] = []
    with open(chunks_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            all_items.append((str(rec["chunk_id"]), str(rec["text"])))

    if benchmark_n is not None:
        bench_items = all_items[:benchmark_n]
        t_b0 = time.perf_counter()
        embs, used_bs = encode_with_oom_backoff(
            model, [t for _, t in bench_items], batch_size=batch_size, use_cuda=use_cuda
        )
        dt = time.perf_counter() - t_b0
        rate = len(bench_items) / dt if dt > 0 else 0.0
        est_full_min = (len(all_items) / rate / 60.0) if rate > 0 else 0.0
        log(
            f"[BENCHMARK] {len(bench_items)} chunks in {dt:.2f}s "
            f"(rate={rate:.2f} chk/s, bs={used_bs}, shape={embs.shape}, dtype={embs.dtype}, "
            f"est_full={est_full_min:.1f} min)"
        )
        return {
            "mode": "benchmark",
            "bench_chunks": len(bench_items),
            "elapsed_sec": round(dt, 2),
            "rate_chunks_per_sec": round(rate, 2),
            "est_full_minutes": round(est_full_min, 1),
        }

    # 5. Check existing shards for resume
    completed_ids = set()
    existing_shards = sorted(shards_dir.glob("chunk_ids_shard_*.csv"))
    next_shard_idx = 0
    if resume and existing_shards:
        for cid_csv in existing_shards:
            idx_str = cid_csv.stem.split("_")[-1]
            npy_path = shards_dir / f"embeddings_shard_{idx_str}.npy"
            if not npy_path.is_file():
                continue
            with open(cid_csv, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    completed_ids.add(row["chunk_id"])
            next_shard_idx = max(next_shard_idx, int(idx_str) + 1)
        log(f"[RESUME] Found {len(completed_ids):,d} already-embedded chunks across {next_shard_idx} shards.")
    elif not resume:
        for p in shards_dir.iterdir():
            p.unlink()

    pending = [(cid, txt) for cid, txt in all_items if cid not in completed_ids]
    log(f"Total input chunks: {len(all_items):,d} | Pending: {len(pending):,d} | shard_size={shard_size}")

    failed_rows: List[Dict[str, object]] = []
    cur_bs = batch_size

    # 6. Process pending chunks into atomic shards
    for start in tqdm(range(0, len(pending), shard_size), desc="Embedding shards"):
        shard_items = pending[start : start + shard_size]
        shard_ids = [cid for cid, _ in shard_items]
        shard_texts = [txt for _, txt in shard_items]

        try:
            embs, cur_bs = encode_with_oom_backoff(model, shard_texts, cur_bs, use_cuda)
            if embs.ndim != 2 or embs.shape != (len(shard_items), expected_dim):
                raise ValueError(f"Bad shard shape {embs.shape}, expected {(len(shard_items), expected_dim)}")
            if embs.dtype != np.float32:
                embs = embs.astype(np.float32)
            if not bool(np.all(np.isfinite(embs))):
                raise ValueError("Non-finite values (NaN or Inf) in shard embeddings")

            shard_tag = f"{next_shard_idx:05d}"
            npy_file = shards_dir / f"embeddings_shard_{shard_tag}.npy"
            cid_file = shards_dir / f"chunk_ids_shard_{shard_tag}.csv"

            atomic_write_npy(npy_file, embs)
            atomic_write_csv(
                cid_file,
                ["chunk_id", "row_index"],
                [{"chunk_id": cid, "row_index": r} for r, cid in enumerate(shard_ids)],
            )
            next_shard_idx += 1
        except Exception as exc:
            log(f"[ERROR] Shard {next_shard_idx} failed ({len(shard_items)} chunks): {exc}")
            for cid in shard_ids:
                failed_rows.append({"chunk_id": cid, "error": str(exc)})

    # 7. Consolidate shard inventory, checksums, and validation report
    shard_entries = []
    consolidated_id_rows = []
    seen_out_ids = set()
    dup_out_ids = 0

    for npy_file in sorted(shards_dir.glob("embeddings_shard_*.npy")):
        tag = npy_file.stem.split("_")[-1]
        cid_file = shards_dir / f"chunk_ids_shard_{tag}.csv"
        arr = np.load(npy_file, allow_pickle=False)
        with open(cid_file, "r", encoding="utf-8", newline="") as f:
            crows = list(csv.DictReader(f))
        if len(crows) != arr.shape[0]:
            raise RuntimeError(f"Row count mismatch in shard {tag}: npy={arr.shape[0]} vs csv={len(crows)}")
        for r_idx, crow in enumerate(crows):
            cid = crow["chunk_id"]
            if cid in seen_out_ids:
                dup_out_ids += 1
            seen_out_ids.add(cid)
            consolidated_id_rows.append(
                {
                    "chunk_id": cid,
                    "shard_file": f"shards/{npy_file.name}",
                    "row_index": r_idx,
                }
            )
        shard_entries.append(
            {
                "shard_index": int(tag),
                "embeddings_file": f"shards/{npy_file.name}",
                "chunk_ids_file": f"shards/{cid_file.name}",
                "num_rows": int(arr.shape[0]),
                "embedding_dim": int(arr.shape[1]),
                "dtype": str(arr.dtype),
                "embeddings_sha256": sha256_file(npy_file),
                "chunk_ids_sha256": sha256_file(cid_file),
            }
        )

    expected_id_set = {cid for cid, _ in all_items}
    missing_ids = len(expected_id_set - seen_out_ids)
    unexpected_ids = len(seen_out_ids - expected_id_set)
    total_sec = time.perf_counter() - t_start

    chunk_ids_master = work_dir / "chunk_ids.csv"
    atomic_write_csv(
        chunk_ids_master,
        ["chunk_id", "shard_file", "row_index"],
        consolidated_id_rows,
    )

    failed_csv = work_dir / "failed_chunk_ids.csv"
    atomic_write_csv(failed_csv, ["chunk_id", "error"], failed_rows)

    output_manifest = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_zip_name": input_zip.name,
        "input_chunks_jsonl_sha256": observed_chunks_sha,
        "model_name": model_name,
        "model_revision": model_revision,
        "embedding_dimension": expected_dim,
        "dtype": expected_dtype,
        "normalize_embeddings": normalize_flag,
        "query_prefix": emb_config["query_prefix"],
        "document_prefix": emb_config["document_prefix"],
        "total_input_chunks": len(all_items),
        "successfully_embedded_chunks": len(seen_out_ids),
        "failed_chunks": len(failed_rows),
        "duplicate_ids": dup_out_ids,
        "missing_ids": missing_ids,
        "unexpected_ids": unexpected_ids,
        "device": device,
        "gpu_model": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": cuda_ver,
        "processing_time_sec": round(total_sec, 2),
        "shards": shard_entries,
        "chunk_ids_csv_sha256": sha256_file(chunk_ids_master),
    }
    manifest_path = work_dir / "embedding_manifest.json"
    manifest_path.write_text(json.dumps(output_manifest, indent=2), encoding="utf-8")

    val_lines = [
        "AILQA GPU EMBEDDING VALIDATION REPORT",
        f"Model: {model_name} @ {model_revision}",
        f"Total input chunks: {len(all_items):,d}",
        f"Successfully embedded: {len(seen_out_ids):,d}",
        f"Failed chunks: {len(failed_rows):,d}",
        f"Missing IDs: {missing_ids:,d} | Duplicate IDs: {dup_out_ids:,d} | Unexpected IDs: {unexpected_ids:,d}",
        f"Shards written: {len(shard_entries)}",
        f"Status: {'PASSED' if (missing_ids == 0 and dup_out_ids == 0 and unexpected_ids == 0 and len(failed_rows) == 0) else 'FAILED'}",
    ]
    val_report_path = work_dir / "validation_report.txt"
    val_report_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    log(f"Packaging output ZIP: {output_zip}")
    log_path = work_dir / "embedding_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p, arc in [
            (chunk_ids_master, "chunk_ids.csv"),
            (manifest_path, "embedding_manifest.json"),
            (log_path, "embedding_log.txt"),
            (val_report_path, "validation_report.txt"),
            (failed_csv, "failed_chunk_ids.csv"),
        ]:
            zf.write(p, arcname=arc)
        for s in shard_entries:
            zf.write(work_dir / s["embeddings_file"], arcname=s["embeddings_file"])
            zf.write(work_dir / s["chunk_ids_file"], arcname=s["chunk_ids_file"])

    return output_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AILQA GPU embedding on ailqa_gpu_input.zip.")
    parser.add_argument("--input-zip", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, default=Path("ailqa_gpu_output.zip"))
    parser.add_argument("--work-dir", type=Path, default=Path("gpu_embed_workdir"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--benchmark", type=int, default=None, help="Run benchmark on first N chunks only.")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = run_gpu_embedding(
        input_zip=args.input_zip,
        output_zip=args.output_zip,
        work_dir=args.work_dir,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        device_arg=args.device,
        resume=not args.no_resume,
        benchmark_n=args.benchmark,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(res, indent=2))
