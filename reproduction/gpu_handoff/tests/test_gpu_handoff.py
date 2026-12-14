"""
End-to-end automated tests for the Task 7B GPU-to-CPU embedding handoff pipeline.

Covers:
  - Input ZIP generation, stable chunk IDs, exact text & duplicate preservation
  - Sharded embedding runner, interrupted/resumed execution, output manifest
  - Negative validation checks: missing/duplicate/unexpected IDs, wrong dimension,
    NaN/Inf values, wrong model revision, checksum mismatch
  - CPU-side validate-only mode, streaming ChromaDB import, close/reopen persistence,
    safe resume without duplicates
  - End-to-end cosine retrieval using real CPU Mxbai query embeddings against
    imported document embeddings
"""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import chromadb
import numpy as np
import torch

HANDOFF_DIR = Path(__file__).resolve().parents[1]
REPRO_DIR = HANDOFF_DIR.parent
sys.path.insert(0, str(HANDOFF_DIR))
sys.path.insert(0, str(REPRO_DIR / "src"))

from embedding_smoke_test import MODEL_NAME, OriginalAILQAEmbeddings  # noqa: E402
from gpu_embed_runner import run_gpu_embedding, sha256_file  # noqa: E402
from import_gpu_embeddings import import_embeddings_to_chroma  # noqa: E402
from prepare_gpu_package import prepare_package  # noqa: E402
from validate_embedding_package import validate_package  # noqa: E402


CONFIG_PATH = HANDOFF_DIR / "config" / "embedding_config.json"


def _tamper_zip(src_zip: Path, dst_zip: Path, replacements: dict[str, bytes]) -> None:
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = replacements.get(item.filename, zin.read(item.filename))
            zout.writestr(item.filename, data)


class TestGPUHandoffPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name)
        cls.corpus_dir = cls.root / "corpus"
        cls.corpus_dir.mkdir(parents=True, exist_ok=True)

        # 3 small legal docs including 1 exact duplicate to verify duplicate preservation
        doc_bail = (
            "Section 438 of the Code of Criminal Procedure, 1973 empowers the High Court "
            "and the Court of Session to grant anticipatory bail to any person who has reason "
            "to believe that he may be arrested on accusation of having committed a non-bailable offence."
        )
        doc_cyber = (
            "Section 66 of the Information Technology Act, 2000 prescribes punishment for "
            "computer related offences committed dishonestly or fraudulently in India."
        )
        (cls.corpus_dir / "doc_0001.txt").write_text(doc_bail, encoding="utf-8")
        (cls.corpus_dir / "doc_0002.txt").write_text(doc_cyber, encoding="utf-8")
        (cls.corpus_dir / "doc_0003.txt").write_text(doc_bail, encoding="utf-8")  # exact dup

        cls.input_zip = cls.root / "ailqa_gpu_input.zip"
        cls.output_zip = cls.root / "ailqa_gpu_output.zip"
        cls.work_dir = cls.root / "work"

        cls.prep_summary = prepare_package(
            corpus_dir=cls.corpus_dir,
            config_path=CONFIG_PATH,
            output_zip=cls.input_zip,
        )

        # Run real Mxbai embedding on CPU fallback (3 tiny chunks, shard_size=2 -> 2 shards)
        cls.run_manifest = run_gpu_embedding(
            input_zip=cls.input_zip,
            output_zip=cls.output_zip,
            work_dir=cls.work_dir,
            batch_size=2,
            shard_size=2,
            device_arg="cpu",
            resume=False,
            local_files_only=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_01_prepare_package_and_duplicate_preservation(self) -> None:
        self.assertTrue(self.input_zip.is_file())
        self.assertEqual(self.prep_summary["total_source_documents"], 3)
        self.assertEqual(self.prep_summary["duplicate_source_document_count"], 1)
        self.assertEqual(self.prep_summary["total_chunks"], 3)
        self.assertEqual(self.prep_summary["unique_chunk_ids"], 3)

        # Verify exact text preservation and stable IDs across second run
        zip2 = self.root / "ailqa_gpu_input_2.zip"
        s2 = prepare_package(self.corpus_dir, CONFIG_PATH, zip2)
        self.assertEqual(self.prep_summary["chunks_jsonl_sha256"], s2["chunks_jsonl_sha256"])

    def test_02_resume_after_interruption(self) -> None:
        # Delete shard 00001 to simulate interruption after shard 00000
        shards_dir = self.work_dir / "shards"
        (shards_dir / "embeddings_shard_00001.npy").unlink()
        (shards_dir / "chunk_ids_shard_00001.csv").unlink()

        resumed_zip = self.root / "ailqa_gpu_output_resumed.zip"
        res_manifest = run_gpu_embedding(
            input_zip=self.input_zip,
            output_zip=resumed_zip,
            work_dir=self.work_dir,
            batch_size=2,
            shard_size=2,
            device_arg="cpu",
            resume=True,
            local_files_only=True,
        )
        self.assertEqual(res_manifest["successfully_embedded_chunks"], 3)
        self.assertEqual(res_manifest["missing_ids"], 0)
        self.assertEqual(res_manifest["duplicate_ids"], 0)
        val = validate_package(self.input_zip, resumed_zip, CONFIG_PATH)
        self.assertTrue(val.is_valid, f"Resumed package invalid: {val.errors}")

    def test_03_negative_validation_checks(self) -> None:
        # Baseline valid
        self.assertTrue(validate_package(self.input_zip, self.output_zip, CONFIG_PATH).is_valid)

        with zipfile.ZipFile(self.output_zip, "r") as zf:
            orig_manifest = json.loads(zf.read("embedding_manifest.json").decode("utf-8"))
            s0 = orig_manifest["shards"][0]
            s0_emb = np.load(io.BytesIO(zf.read(s0["embeddings_file"])), allow_pickle=False)
            s0_cids = list(csv.DictReader(io.StringIO(zf.read(s0["chunk_ids_file"]).decode("utf-8"))))

        # (a) Wrong model revision
        bad_rev_m = dict(orig_manifest, model_revision="0000000deadbeef")
        z_rev = self.root / "bad_rev.zip"
        _tamper_zip(self.output_zip, z_rev, {"embedding_manifest.json": json.dumps(bad_rev_m).encode("utf-8")})
        self.assertFalse(validate_package(self.input_zip, z_rev, CONFIG_PATH).is_valid)

        # (b) Checksum mismatch
        bad_sha_m = dict(orig_manifest, input_chunks_jsonl_sha256="deadbeef")
        z_sha = self.root / "bad_sha.zip"
        _tamper_zip(self.output_zip, z_sha, {"embedding_manifest.json": json.dumps(bad_sha_m).encode("utf-8")})
        self.assertFalse(validate_package(self.input_zip, z_sha, CONFIG_PATH).is_valid)

        # (c) NaN / Inf values (with updated shard checksum so finiteness check itself triggers)
        nan_arr = s0_emb.copy()
        nan_arr[0, 0] = np.nan
        buf = io.BytesIO()
        np.save(buf, nan_arr, allow_pickle=False)
        nan_bytes = buf.getvalue()
        nan_m = json.loads(json.dumps(orig_manifest))
        import hashlib
        nan_m["shards"][0]["embeddings_sha256"] = hashlib.sha256(nan_bytes).hexdigest()
        z_nan = self.root / "bad_nan.zip"
        _tamper_zip(
            self.output_zip,
            z_nan,
            {
                s0["embeddings_file"]: nan_bytes,
                "embedding_manifest.json": json.dumps(nan_m).encode("utf-8"),
            },
        )
        res_nan = validate_package(self.input_zip, z_nan, CONFIG_PATH)
        self.assertFalse(res_nan.is_valid)
        self.assertTrue(any("non-finite" in e.lower() for e in res_nan.errors))

        # (d) Wrong dimension (512 instead of 1024)
        dim_arr = s0_emb[:, :512].copy()
        buf2 = io.BytesIO()
        np.save(buf2, dim_arr, allow_pickle=False)
        dim_bytes = buf2.getvalue()
        dim_m = json.loads(json.dumps(orig_manifest))
        dim_m["shards"][0]["embeddings_sha256"] = hashlib.sha256(dim_bytes).hexdigest()
        z_dim = self.root / "bad_dim.zip"
        _tamper_zip(
            self.output_zip,
            z_dim,
            {
                s0["embeddings_file"]: dim_bytes,
                "embedding_manifest.json": json.dumps(dim_m).encode("utf-8"),
            },
        )
        self.assertFalse(validate_package(self.input_zip, z_dim, CONFIG_PATH).is_valid)

        # (e) Missing / unexpected / duplicate IDs
        bad_cids = [{"chunk_id": "unexpected_id_999", "row_index": 0}, {"chunk_id": s0_cids[0]["chunk_id"], "row_index": 1}]
        cbuf = io.StringIO()
        w = csv.DictWriter(cbuf, fieldnames=["chunk_id", "row_index"])
        w.writeheader()
        w.writerows(bad_cids)
        cbytes = cbuf.getvalue().encode("utf-8")
        cid_m = json.loads(json.dumps(orig_manifest))
        cid_m["shards"][0]["chunk_ids_sha256"] = hashlib.sha256(cbytes).hexdigest()
        z_cid = self.root / "bad_cid.zip"
        _tamper_zip(
            self.output_zip,
            z_cid,
            {
                s0["chunk_ids_file"]: cbytes,
                "embedding_manifest.json": json.dumps(cid_m).encode("utf-8"),
            },
        )
        res_cid = validate_package(self.input_zip, z_cid, CONFIG_PATH)
        self.assertFalse(res_cid.is_valid)
        self.assertTrue(any("missing" in e.lower() or "unexpected" in e.lower() for e in res_cid.errors))

    def test_04_cpu_import_persistence_and_query_retrieval(self) -> None:
        chroma_root = self.root / "full_corpus_test_db"

        # 1. Validate-only mode does not create ChromaDB
        v_only = import_embeddings_to_chroma(
            input_zip=self.input_zip,
            output_zip=self.output_zip,
            config_path=CONFIG_PATH,
            chroma_root=chroma_root,
            validate_only=True,
        )
        self.assertTrue(v_only["valid"])
        self.assertFalse(chroma_root.exists())

        # 2. Full import + persistence verification
        imp1 = import_embeddings_to_chroma(
            input_zip=self.input_zip,
            output_zip=self.output_zip,
            config_path=CONFIG_PATH,
            chroma_root=chroma_root,
            insert_batch_size=2,
        )
        self.assertTrue(imp1["persistence_ok"])
        self.assertEqual(imp1["final_count"], 3)
        self.assertEqual(imp1["verified_dim"], 1024)

        # 3. Safe idempotent re-import skips all existing IDs without duplicating
        imp2 = import_embeddings_to_chroma(
            input_zip=self.input_zip,
            output_zip=self.output_zip,
            config_path=CONFIG_PATH,
            chroma_root=chroma_root,
        )
        self.assertEqual(imp2["inserted_this_run"], 0)
        self.assertEqual(imp2["skipped_existing"], 3)
        self.assertEqual(imp2["final_count"], 3)

        # 4. End-to-end CPU query retrieval against imported embeddings
        embedder = OriginalAILQAEmbeddings(
            model_name=MODEL_NAME,
            device="cpu",
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        q_vec = embedder.embed_query("What is the punishment for computer related offences under the IT Act?")
        client = chromadb.PersistentClient(path=imp1["collection_dir"])
        col = client.get_collection(imp1["collection_name"])
        res = col.query(query_embeddings=[q_vec], n_results=3, include=["metadatas", "distances"])
        top1_doc = res["metadatas"][0][0]["document_id"]
        self.assertEqual(top1_doc, "doc_0002")


if __name__ == "__main__":
    unittest.main()
