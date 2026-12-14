"""
Strict CPU-side validator for `ailqa_gpu_output.zip` against `ailqa_gpu_input.zip`
and `embedding_config.json`.

Zero CUDA/GPU dependencies. Never modifies ChromaDB.
Validates:
  1. Input `chunks.jsonl` SHA-256 checksum matches output manifest.
  2. Model identifier, pinned revision, normalization=False, and prefixes=None match.
  3. Embedding dimension == 1024 and dtype == float32 across all shards.
  4. Shard SHA-256 checksums match output manifest.
  5. Every expected chunk_id occurs exactly once (0 missing, 0 duplicate, 0 unexpected).
  6. Zero failed chunks in `failed_chunk_ids.csv`.
  7. All vector values are finite (no NaN or Inf).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

import numpy as np


@dataclass
class PackageValidationResult:
    is_valid: bool
    expected_chunks: int
    observed_chunks: int
    num_shards: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_package(
    input_zip: Path,
    output_zip: Path,
    config_path: Path,
) -> PackageValidationResult:
    errors: List[str] = []
    warnings: List[str] = []

    if not input_zip.is_file():
        return PackageValidationResult(False, 0, 0, 0, [f"Missing input ZIP: {input_zip}"])
    if not output_zip.is_file():
        return PackageValidationResult(False, 0, 0, 0, [f"Missing output ZIP: {output_zip}"])

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    exp_model = str(cfg["model_name"])
    exp_rev = str(cfg["model_revision"])
    exp_dim = int(cfg["embedding_dimension"])
    exp_dtype = str(cfg["output_dtype"])

    # Read expected chunk IDs and chunks.jsonl checksum from input ZIP
    expected_ids: Set[str] = set()
    with zipfile.ZipFile(input_zip, "r") as z_in:
        chunks_bytes = z_in.read("chunks.jsonl")
        actual_chunks_sha = sha256_bytes(chunks_bytes)
        in_manifest = json.loads(z_in.read("input_manifest.json").decode("utf-8"))
        if in_manifest["file_checksums_sha256"]["chunks.jsonl"] != actual_chunks_sha:
            errors.append("Input ZIP internal chunks.jsonl SHA-256 mismatch.")
        for line in chunks_bytes.decode("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            expected_ids.add(str(rec["chunk_id"]))

    # Validate output ZIP
    observed_ids: Set[str] = set()
    duplicate_ids: List[str] = []
    num_shards = 0

    with zipfile.ZipFile(output_zip, "r") as z_out:
        names = set(z_out.namelist())
        for req in [
            "embedding_manifest.json",
            "chunk_ids.csv",
            "failed_chunk_ids.csv",
            "validation_report.txt",
        ]:
            if req not in names:
                errors.append(f"Missing required file in output ZIP: {req}")
        if errors:
            return PackageValidationResult(False, len(expected_ids), 0, 0, errors, warnings)

        out_manifest = json.loads(z_out.read("embedding_manifest.json").decode("utf-8"))

        # 1. Input checksum match
        if out_manifest.get("input_chunks_jsonl_sha256") != actual_chunks_sha:
            errors.append(
                f"Input checksum mismatch: input={actual_chunks_sha}, "
                f"output_manifest={out_manifest.get('input_chunks_jsonl_sha256')}"
            )

        # 2. Model name, revision, dtype, dim, normalization, prefixes
        if out_manifest.get("model_name") != exp_model:
            errors.append(f"Model mismatch: expected {exp_model}, got {out_manifest.get('model_name')}")
        if out_manifest.get("model_revision") != exp_rev:
            errors.append(f"Model revision mismatch: expected {exp_rev}, got {out_manifest.get('model_revision')}")
        if int(out_manifest.get("embedding_dimension", -1)) != exp_dim:
            errors.append(f"Dimension mismatch in manifest: expected {exp_dim}, got {out_manifest.get('embedding_dimension')}")
        if str(out_manifest.get("dtype")) != exp_dtype:
            errors.append(f"Dtype mismatch in manifest: expected {exp_dtype}, got {out_manifest.get('dtype')}")
        if bool(out_manifest.get("normalize_embeddings", True)) is not False:
            errors.append("Normalization must be False.")
        if out_manifest.get("query_prefix") is not None or out_manifest.get("document_prefix") is not None:
            errors.append("Prefixes must be None.")

        # 3. Failed chunks file must be empty
        failed_text = z_out.read("failed_chunk_ids.csv").decode("utf-8")
        failed_rows = list(csv.DictReader(io.StringIO(failed_text)))
        if failed_rows:
            errors.append(f"Output package contains {len(failed_rows)} failed chunks.")

        # 4. Validate every shard (checksum, shape, dtype, finiteness, exact IDs)
        shards = out_manifest.get("shards", [])
        num_shards = len(shards)
        if num_shards == 0:
            errors.append("Output manifest lists 0 shards.")

        for s in shards:
            emb_name = s["embeddings_file"]
            cid_name = s["chunk_ids_file"]
            if emb_name not in names or cid_name not in names:
                errors.append(f"Missing shard files: {emb_name} or {cid_name}")
                continue

            emb_bytes = z_out.read(emb_name)
            cid_bytes = z_out.read(cid_name)

            if sha256_bytes(emb_bytes) != s.get("embeddings_sha256"):
                errors.append(f"Checksum mismatch for {emb_name}")
            if sha256_bytes(cid_bytes) != s.get("chunk_ids_sha256"):
                errors.append(f"Checksum mismatch for {cid_name}")

            arr = np.load(io.BytesIO(emb_bytes), allow_pickle=False)
            crows = list(csv.DictReader(io.StringIO(cid_bytes.decode("utf-8"))))

            if arr.ndim != 2 or arr.shape[1] != exp_dim:
                errors.append(f"{emb_name}: invalid shape {arr.shape}, expected (*, {exp_dim})")
            if str(arr.dtype) != exp_dtype:
                errors.append(f"{emb_name}: invalid dtype {arr.dtype}, expected {exp_dtype}")
            if arr.shape[0] != len(crows):
                errors.append(f"{emb_name}: row count {arr.shape[0]} != {cid_name} count {len(crows)}")
            if not bool(np.all(np.isfinite(arr))):
                errors.append(f"{emb_name}: non-finite values (NaN/Inf) detected")

            for row in crows:
                cid = row["chunk_id"]
                if cid in observed_ids:
                    duplicate_ids.append(cid)
                observed_ids.add(cid)

    missing_ids = expected_ids - observed_ids
    unexpected_ids = observed_ids - expected_ids
    if duplicate_ids:
        errors.append(f"Duplicate chunk IDs in output shards: {len(duplicate_ids)} (e.g. {duplicate_ids[:3]})")
    if missing_ids:
        errors.append(f"Missing chunk IDs: {len(missing_ids)} (e.g. {sorted(missing_ids)[:3]})")
    if unexpected_ids:
        errors.append(f"Unexpected chunk IDs: {len(unexpected_ids)} (e.g. {sorted(unexpected_ids)[:3]})")

    return PackageValidationResult(
        is_valid=(len(errors) == 0),
        expected_chunks=len(expected_ids),
        observed_chunks=len(observed_ids),
        num_shards=num_shards,
        errors=errors,
        warnings=warnings,
    )


def parse_args() -> argparse.Namespace:
    handoff_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Validate ailqa_gpu_output.zip before CPU import.")
    parser.add_argument("--input-zip", type=Path, default=handoff_dir / "friend_package" / "ailqa_gpu_input.zip")
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=handoff_dir / "config" / "embedding_config.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = validate_package(args.input_zip, args.output_zip, args.config)
    print(f"valid: {res.is_valid}")
    print(f"expected_chunks: {res.expected_chunks}")
    print(f"observed_chunks: {res.observed_chunks}")
    print(f"num_shards: {res.num_shards}")
    if res.errors:
        print(f"errors ({len(res.errors)}):")
        for e in res.errors:
            print(f"  - {e}")
        sys.exit(1)
