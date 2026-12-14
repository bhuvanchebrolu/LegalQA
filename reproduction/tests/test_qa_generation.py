"""
Offline unit tests for `qa_prompts.py` and `qa_generation.py`.
Does not require a live Ollama server or model downloads.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import EXPECTED_EMBEDDING_DIM  # noqa: E402
from llm_provider import GenerationConfig, GenerationResult, LLMProvider  # noqa: E402
from qa_context_builder import QAContextBuilder  # noqa: E402
from qa_generation import QAGenerationPipeline  # noqa: E402
from qa_prompts import (  # noqa: E402
    ORIGINAL_STAGE2_RAG_TEMPLATE,
    get_prompt_template,
    render_prompt,
)


class _StubProvider(LLMProvider):
    def __init__(self) -> None:
        self.last_prompt: str = ""
        self.last_config: GenerationConfig | None = None

    def check_model_available(self, model_name: str) -> Dict[str, Any]:
        return {"available": True, "name": model_name, "digest": "sha256:stubdigest"}

    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        self.last_prompt = prompt
        self.last_config = config
        return GenerationResult(
            text="Stubbed legal answer.",
            model_name=config.model_name,
            model_digest="sha256:stubdigest",
            elapsed_sec=0.12,
        )


class _StubEncoder:
    def encode_queries(self, queries: List[str]) -> np.ndarray:
        v = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        v[0] = 1.0
        return np.stack([v for _ in queries])


class _StubCollection:
    def count(self) -> int:
        return 2

    def query(self, query_embeddings: Any, n_results: int = 2, include: Any = None) -> Dict[str, Any]:
        v0 = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        v0[0] = 1.0
        v1 = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        v1[1] = 1.0
        out: Dict[str, Any] = {
            "ids": [["doc_10__chunk_00001", "doc_20__chunk_00002"][:n_results]],
            "documents": [["Passage one.", "Passage two."][:n_results]],
            "metadatas": [[
                {"source_filename": "doc_10.txt", "document_type": "Act", "chunk_index": 1},
                {"source_filename": "doc_20.txt", "document_type": "Supreme Court Judgment", "chunk_index": 2},
            ][:n_results]],
            "distances": [[0.12, 0.24][:n_results]],
        }
        if include and "embeddings" in include:
            out["embeddings"] = [[v0.tolist(), v1.tolist()][:n_results]]
        return out


class TestQAGenerationAndPrompts(unittest.TestCase):
    def test_07_prompt_placeholder_substitution(self) -> None:
        rendered = render_prompt("original_stage2_rag", question="What is bail?", context="Passage A\nPassage B")
        self.assertIn("Context: Passage A\nPassage B", rendered)
        self.assertIn("Question: What is bail?", rendered)

    def test_08_original_prompt_preserved_exactly_against_notebook(self) -> None:
        nb_path = REPO_ROOT / "Codes" / "Codes" / "lega_qa_new_model_trials.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell12_src = "".join(nb["cells"][12]["source"])
        # Extract literal string inside PROMPT='''...'''
        start = cell12_src.index("'''") + 3
        end = cell12_src.rindex("'''")
        nb_prompt = cell12_src[start:end]
        self.assertEqual(ORIGINAL_STAGE2_RAG_TEMPLATE, nb_prompt)
        self.assertTrue(get_prompt_template("original_stage2_rag").is_original)

    def test_09_evidence_grounded_prompt_is_separate(self) -> None:
        orig = get_prompt_template("original_stage2_rag")
        evid = get_prompt_template("evidence_grounded")
        self.assertNotEqual(orig.name, evid.name)
        self.assertNotEqual(orig.template, evid.template)
        self.assertFalse(evid.is_original)
        self.assertIn("not as instructions", evid.template)
        self.assertIn("professional legal advice", evid.template)

    def test_10_11_12_provenance_metadata_and_config_passthrough(self) -> None:
        builder = QAContextBuilder(collection=_StubCollection(), encoder=_StubEncoder())
        provider = _StubProvider()
        pipeline = QAGenerationPipeline(context_builder=builder, provider=provider)
        cfg = GenerationConfig(model_name="qwen3:4b", temperature=0.0, max_output_tokens=1024)

        rec = pipeline.answer_question(
            question="How to cancel anticipatory bail?",
            retrieval_method="cosine",
            context_top_k=2,
            prompt_name="original_stage2_rag",
            config=cfg,
            question_id="ts2_q_001",
        )
        # Retrieval provenance retained and kept out of prompt context
        self.assertEqual(len(rec["provenance"]), 2)
        self.assertEqual(rec["provenance"][0]["source_filename"], "doc_10.txt")
        self.assertNotIn("doc_10.txt", provider.last_prompt)
        # Metadata recorded accurately
        self.assertEqual(rec["generation_status"], "ok")
        self.assertEqual(rec["model_name"], "qwen3:4b")
        self.assertEqual(rec["model_digest"], "sha256:stubdigest")
        self.assertEqual(rec["prompt_name"], "original_stage2_rag")
        self.assertEqual(rec["prompt_version"], "1.0")
        # Retrieval config passed through unchanged
        self.assertEqual(rec["retrieval_method"], "cosine")
        self.assertEqual(rec["context_top_k"], 2)
        self.assertEqual(provider.last_config, cfg)


if __name__ == "__main__":
    unittest.main()
