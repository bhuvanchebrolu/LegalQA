"""
Unit tests for `qa_context_builder.py` using synthetic fixtures and mocks
(no live model downloads or ChromaDB mutations).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import EXPECTED_EMBEDDING_DIM  # noqa: E402
from qa_context_builder import (  # noqa: E402
    QAContextBuilder,
    build_context,
    format_context,
    validate_query_embedding,
)


class _MockEncoder:
    def __init__(self, vec: np.ndarray) -> None:
        self._vec = vec

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        return np.stack([self._vec for _ in queries])


class _MockCollection:
    """Read-only mock ChromaDB collection that tracks if any mutating method is called."""

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self._items = items
        self.mutated = False

    def count(self) -> int:
        return len(self._items)

    def add(self, *args: Any, **kwargs: Any) -> None:
        self.mutated = True
        raise AssertionError("Collection must never be mutated")

    def upsert(self, *args: Any, **kwargs: Any) -> None:
        self.mutated = True
        raise AssertionError("Collection must never be mutated")

    def delete(self, *args: Any, **kwargs: Any) -> None:
        self.mutated = True
        raise AssertionError("Collection must never be mutated")

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 5,
        include: List[str] | None = None,
    ) -> Dict[str, Any]:
        sub = self._items[:n_results]
        out: Dict[str, Any] = {
            "ids": [[it["id"] for it in sub]],
            "documents": [[it["doc"] for it in sub]],
            "metadatas": [[it["meta"] for it in sub]],
            "distances": [[it["dist"] for it in sub]],
        }
        if include and "embeddings" in include:
            out["embeddings"] = [[it["emb"] for it in sub]]
        return out


def _make_unit(idx: int) -> np.ndarray:
    v = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
    v[idx] = 1.0
    return v


class TestQAContextBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.q_vec = (0.8 * _make_unit(0) + 0.6 * _make_unit(1)).astype(np.float32)
        # 5 synthetic chunks: chunk 0 & 1 are identical embeddings (e0), while chunk 2 is e1
        # (orthogonal to chunk 0, sim=0.6 with q) so MMR selects chunk 2 over redundant chunk 1.
        self.items = [
            {
                "id": "doc_1__chunk_00000",
                "doc": "First legal passage.",
                "meta": {"source_filename": "doc_1.txt", "document_type": "Act", "chunk_index": 0},
                "dist": 0.10,
                "emb": _make_unit(0).tolist(),
            },
            {
                "id": "doc_2__chunk_00001",
                "doc": "Second redundant passage.",
                "meta": {"source_filename": "doc_2.txt", "document_type": "Act", "chunk_index": 1},
                "dist": 0.11,
                "emb": _make_unit(0).tolist(),
            },
            {
                "id": "doc_3__chunk_00002",
                "doc": "Third diverse passage.",
                "meta": {"source_filename": "doc_3.txt", "document_type": "Supreme Court Judgment", "chunk_index": 2},
                "dist": 0.20,
                "emb": _make_unit(1).tolist(),
            },
            {
                "id": "doc_4__chunk_00003",
                "doc": "Fourth legal passage.",
                "meta": {"source_filename": "doc_4.txt", "document_type": "Legal Article", "chunk_index": 3},
                "dist": 0.25,
                "emb": (0.7 * _make_unit(0) + 0.7 * _make_unit(2)).tolist(),
            },
            {
                "id": "doc_5__chunk_00004",
                "doc": "Fifth legal passage.",
                "meta": {"source_filename": "doc_5.txt", "document_type": "Supreme Court Judgment", "chunk_index": 4},
                "dist": 0.30,
                "emb": (0.6 * _make_unit(0) + 0.8 * _make_unit(3)).tolist(),
            },
        ]
        self.col = _MockCollection(self.items)
        self.enc = _MockEncoder(self.q_vec)
        self.builder = QAContextBuilder(collection=self.col, encoder=self.enc)

    def test_01_newline_joining_and_no_metadata_leak(self) -> None:
        rec = build_context("What is bail?", retrieval_method="cosine", top_k=2, builder=self.builder)
        self.assertEqual(rec["context"], "First legal passage.\nSecond redundant passage.")
        self.assertNotIn("doc_1.txt", rec["context"])
        self.assertNotIn("doc_1__chunk_00000", rec["context"])
        self.assertNotIn("Act", rec["context"])

    def test_02_order_preserved_and_top_k_enforced(self) -> None:
        rec2 = self.builder.build_context("Q", retrieval_method="cosine", top_k=2)
        rec5 = self.builder.build_context("Q", retrieval_method="cosine", top_k=5)
        self.assertEqual(rec2["num_passages"], 2)
        self.assertEqual(rec2["chunk_ids"], ["doc_1__chunk_00000", "doc_2__chunk_00001"])
        self.assertEqual(rec5["num_passages"], 5)
        self.assertEqual(rec5["chunk_ids"][-1], "doc_5__chunk_00004")
        with self.assertRaises(ValueError):
            self.builder.build_context("Q", retrieval_method="cosine", top_k=3)

    def test_03_mmr_diversifies_over_redundant_chunk(self) -> None:
        rec_mmr = self.builder.build_context("Q", retrieval_method="mmr", top_k=2)
        self.assertEqual(rec_mmr["num_passages"], 2)
        # First chunk is doc_1, second should skip redundant doc_2 in favor of diverse doc_3
        self.assertEqual(rec_mmr["chunk_ids"][0], "doc_1__chunk_00000")
        self.assertEqual(rec_mmr["chunk_ids"][1], "doc_3__chunk_00002")
        self.assertEqual(rec_mmr["context"], "First legal passage.\nThird diverse passage.")

    def test_04_empty_retrieval_handled_safely(self) -> None:
        empty_col = _MockCollection([])
        b = QAContextBuilder(collection=empty_col, encoder=self.enc)
        rec = b.build_context("Q", retrieval_method="mmr", top_k=2)
        self.assertEqual(rec["num_passages"], 0)
        self.assertEqual(rec["context"], "")
        self.assertEqual(rec["passages"], [])
        self.assertEqual(rec["provenance"], [])
        self.assertEqual(format_context([]), "")

    def test_05_invalid_and_nonfinite_embeddings_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_query_embedding(np.zeros(512, dtype=np.float32))
        bad_nan = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        bad_nan[10] = np.nan
        with self.assertRaises(ValueError):
            validate_query_embedding(bad_nan)
        bad_inf = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        bad_inf[10] = np.inf
        with self.assertRaises(ValueError):
            validate_query_embedding(bad_inf)

    def test_06_provenance_separate_and_collection_unmodified(self) -> None:
        rec = self.builder.build_context("Q", retrieval_method="cosine", top_k=2)
        self.assertEqual(len(rec["provenance"]), 2)
        self.assertEqual(rec["provenance"][0]["source_filename"], "doc_1.txt")
        self.assertEqual(rec["provenance"][0]["rank"], 1)
        self.assertEqual(rec["provenance"][1]["source_filename"], "doc_2.txt")
        self.assertFalse(self.col.mutated)


if __name__ == "__main__":
    unittest.main()
