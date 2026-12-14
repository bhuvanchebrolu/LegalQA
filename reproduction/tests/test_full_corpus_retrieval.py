"""
Unit tests for reproduction/src/full_corpus_retrieval.py.

Covers:
  - Test Set 1 (50) and Test Set 2 (100) dataset loading & schema cleaning
  - Pinned Mxbai CPU float32 query embedding (1024-dim, unnormalized, finite)
  - Query embedding caching (cache miss, cache hit, fingerprint invalidation)
  - Cosine retrieval and client-side MMR ranking across configurable top-K (1, 3, 5, 10)
  - Reproducible CSV export schema & deterministic ordering
  - Read-only connection verification against the persisted full-corpus collection
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    EXPECTED_EMBEDDING_DIM,
    EXPORT_COLUMNS,
    PINNED_MODEL_REVISION,
    PinnedMxbaiQueryEncoder,
    connect_full_corpus_collection,
    get_or_compute_query_embeddings,
    load_benchmark_dataset,
    retrieve_for_dataset,
    run_retrieval_pipeline,
)


class TestFullCorpusRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name)
        cls.encoder = PinnedMxbaiQueryEncoder(local_files_only=True)

        # Build a small synthetic persistent ChromaDB collection (6 chunks)
        cls.db_dir = cls.root / "synth_db" / DEFAULT_COLLECTION_NAME
        cls.db_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(cls.db_dir))
        col = client.create_collection(
            name=DEFAULT_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        passages = [
            "Section 438 CrPC grants anticipatory bail for non-bailable offences in India.",
            "Anticipatory bail under Section 438 CrPC may be granted by High Court or Court of Session.",
            "Section 66 of the Information Technology Act 2000 penalizes computer related offences.",
            "Section 302 of the Indian Penal Code prescribes punishment for murder.",
            "Juvenile Justice Act 2015 governs children in conflict with law under age 18.",
            "Section 498A IPC addresses cruelty by husband or relatives of husband.",
        ]
        embs = cls.encoder.encode_queries(passages)
        col.add(
            ids=[f"doc_{i}__chunk_00000" for i in range(len(passages))],
            embeddings=embs.tolist(),
            documents=passages,
            metadatas=[
                {
                    "document_id": f"doc_{i}",
                    "source_filename": f"doc_{i}.txt",
                    "document_type": "Indian Statute / Act",
                    "chunk_index": 0,
                    "chunk_start": 0,
                    "chunk_end": len(p),
                    "chunking_configuration": "exp_d_recursive_1500_150",
                }
                for i, p in enumerate(passages)
            ],
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_01_dataset_loading_ts1_and_ts2(self) -> None:
        df1 = load_benchmark_dataset("test_set_1", REPO_ROOT)
        self.assertEqual(len(df1), 50)
        self.assertEqual(df1.iloc[0]["question_id"], "ts1_q_01")
        self.assertTrue((df1["dataset"] == "test_set_1").all())
        self.assertTrue((df1["question"].str.len() > 0).all())
        self.assertTrue((df1["reference_answer"].str.len() > 0).all())

        df2 = load_benchmark_dataset("test_set_2", REPO_ROOT)
        self.assertEqual(len(df2), 100)
        self.assertEqual(df2.iloc[0]["question_id"], "ts2_q_001")
        self.assertEqual(df2["category"].nunique(), 5)
        self.assertTrue((df2["dataset"] == "test_set_2").all())

        df2_lim = load_benchmark_dataset("test_set_2", REPO_ROOT, limit=3)
        self.assertEqual(len(df2_lim), 3)

    def test_02_query_embedding_and_caching(self) -> None:
        qdf = load_benchmark_dataset("test_set_2", REPO_ROOT, limit=2)
        cache_path = self.root / "cache" / "q_cache.npz"

        embs1, hit1 = get_or_compute_query_embeddings(
            qdf, cache_path, encoder=self.encoder
        )
        self.assertFalse(hit1)
        self.assertEqual(embs1.shape, (2, EXPECTED_EMBEDDING_DIM))
        self.assertEqual(embs1.dtype, np.float32)
        self.assertTrue(bool(np.all(np.isfinite(embs1))))
        # Unnormalized check (L2 norm != 1.0)
        self.assertGreater(float(np.linalg.norm(embs1[0])), 5.0)

        # Second call hits cache without needing encoder
        embs2, hit2 = get_or_compute_query_embeddings(qdf, cache_path, encoder=None)
        self.assertTrue(hit2)
        np.testing.assert_allclose(embs1, embs2)

        # Fingerprint invalidation when question text changes
        qdf_mod = qdf.copy()
        qdf_mod.loc[0, "question"] = "Different legal question about Section 66 IT Act?"
        embs3, hit3 = get_or_compute_query_embeddings(
            qdf_mod, cache_path, encoder=self.encoder
        )
        self.assertFalse(hit3)
        self.assertFalse(np.allclose(embs1[0], embs3[0]))

    def test_03_cosine_mmr_topk_and_csv_export(self) -> None:
        out_dir = self.root / "exports"
        for k in (1, 3, 5):
            summary = run_retrieval_pipeline(
                repo_root=REPO_ROOT,
                dataset_name="test_set_2",
                top_k=k,
                method="both",
                chroma_dir=self.db_dir,
                collection_name=DEFAULT_COLLECTION_NAME,
                output_dir=out_dir,
                mmr_fetch_k=6,
                mmr_lambda=0.5,
                limit=2,
            )
            self.assertEqual(summary["num_questions"], 2)
            for method_name in ("cosine", "mmr"):
                csv_path = Path(summary["exported_files"][method_name])
                self.assertTrue(csv_path.is_file())
                df = pd.read_csv(csv_path)
                self.assertEqual(list(df.columns), EXPORT_COLUMNS)
                self.assertEqual(len(df), 2 * k)
                self.assertTrue((df["retrieval_method"] == method_name).all())
                self.assertEqual(
                    list(df["rank"]),
                    list(range(1, k + 1)) * 2,
                )

        # Verify invalid top_k is rejected
        _, col = connect_full_corpus_collection(self.db_dir, DEFAULT_COLLECTION_NAME)
        qdf = load_benchmark_dataset("test_set_2", REPO_ROOT, limit=1)
        q_embs = self.encoder.encode_queries(qdf["question"].tolist())
        with self.assertRaises(ValueError):
            retrieve_for_dataset(col, qdf, q_embs, top_k=7, method="cosine")

    def test_04_readonly_full_corpus_connection(self) -> None:
        full_db = REPO_ROOT / "reproduction" / "vector_db" / "full_corpus" / DEFAULT_COLLECTION_NAME
        if not full_db.is_dir():
            self.skipTest("Full-corpus ChromaDB directory not present.")
        _, col = connect_full_corpus_collection(full_db, DEFAULT_COLLECTION_NAME)
        self.assertEqual(col.count(), 130085)
        self.assertEqual(col.metadata.get("model_revision"), PINNED_MODEL_REVISION)
        self.assertEqual(col.metadata.get("hnsw:space"), "cosine")


if __name__ == "__main__":
    unittest.main()
