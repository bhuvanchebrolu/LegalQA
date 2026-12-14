"""
Automated offline tests for per-question atomic checkpointing and safe resume
in `reproduction/src/qa_generation.py`.

Uses mocked provider and collection responses — zero Ollama calls.
Covers all 12 required scenarios including interruption recovery.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from full_corpus_retrieval import EXPECTED_EMBEDDING_DIM  # noqa: E402
from llm_provider import (  # noqa: E402
    GenerationConfig,
    GenerationResult,
    LLMProvider,
    OllamaTimeoutError,
)
from qa_context_builder import QAContextBuilder  # noqa: E402
from qa_generation import (  # noqa: E402
    CheckpointConfigMismatchError,
    atomic_write_json,
    compute_config_fingerprint,
    is_record_complete_success,
    run_generation_batch,
    validate_checkpoint_file,
)


class _MockCollection:
    def count(self) -> int:
        return 2

    def query(self, query_embeddings: Any, n_results: int = 2, include: Any = None) -> Dict[str, Any]:
        v0 = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        v0[0] = 1.0
        v1 = np.zeros(EXPECTED_EMBEDDING_DIM, dtype=np.float32)
        v1[1] = 1.0
        out: Dict[str, Any] = {
            "ids": [["doc_1__chunk_00001", "doc_2__chunk_00002"][:n_results]],
            "documents": [["Passage 1.", "Passage 2."][:n_results]],
            "metadatas": [[
                {"source_filename": "doc_1.txt", "document_type": "Act", "chunk_index": 1},
                {"source_filename": "doc_2.txt", "document_type": "Supreme Court Judgment", "chunk_index": 2},
            ][:n_results]],
            "distances": [[0.11, 0.22][:n_results]],
        }
        if include and "embeddings" in include:
            out["embeddings"] = [[v0.tolist(), v1.tolist()][:n_results]]
        return out


class _MockProvider(LLMProvider):
    def __init__(self, behaviors: Dict[str, Any] | None = None) -> None:
        self.behaviors = behaviors or {}
        self.calls: List[str] = []

    def check_model_available(self, model_name: str) -> Dict[str, Any]:
        return {"available": True, "name": model_name, "digest": "sha256:mockdigest"}

    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        # Extract question marker from prompt
        marker = "unknown"
        for key in self.behaviors:
            if key in prompt:
                marker = key
                break
        self.calls.append(marker)
        action = self.behaviors.get(marker, f"Answer for {marker}")
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, tuple):
            text, done_reason = action
            return GenerationResult(
                text=text,
                model_name=config.model_name,
                model_digest="sha256:mockdigest",
                elapsed_sec=0.05,
                prompt_eval_count=100,
                eval_count=40,
                done_reason=done_reason,
            )
        return GenerationResult(
            text=str(action),
            model_name=config.model_name,
            model_digest="sha256:mockdigest",
            elapsed_sec=0.05,
            prompt_eval_count=100,
            eval_count=40,
            done_reason="stop",
        )


def _make_questions(n: int = 3) -> Tuple[pd.DataFrame, np.ndarray]:
    rows = [
        {
            "question_id": f"ts2_q_{i + 1:03d}",
            "question": f"Legal question Q{i + 1}?",
            "reference_answer": f"Ref {i + 1}",
            "category": "Criminal_law",
            "dataset": "test_set_2",
        }
        for i in range(n)
    ]
    df = pd.DataFrame(rows)
    embs = np.zeros((n, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
    embs[:, 0] = 1.0
    return df, embs


class TestQACheckpointResume(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = QAContextBuilder(collection=_MockCollection())

    def test_01_02_03_10_11_checkpoint_creation_resume_order_and_provenance(self) -> None:
        """Covers: 1) checkpoint creation, 2) resume skips completed, 3) processes missing,
        10) original question ordering, 11) provenance preservation."""
        qdf, embs = _make_questions(3)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # First run on all 3 questions, where Q3 fails (timeout) so only Q1 & Q2 checkpoint
            p1 = _MockProvider({"Q1?": "Ans 1", "Q2?": "Ans 2", "Q3?": OllamaTimeoutError("timeout")})
            meta1 = run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=p1,
            )
            self.assertEqual(meta1["checkpoint_summary"]["newly_completed"], 2)
            self.assertTrue((out_dir / "checkpoints" / "ts2_q_001.json").is_file())
            self.assertTrue((out_dir / "checkpoints" / "ts2_q_002.json").is_file())
            self.assertFalse((out_dir / "checkpoints" / "ts2_q_003.json").exists())
            self.assertFalse((out_dir / "checkpoints" / "ts2_q_001.json.tmp").exists())

            # Resume on all 3 questions: Q1 & Q2 skipped, only Q3 generated
            p2 = _MockProvider({"Q1?": "NEW1", "Q2?": "NEW2", "Q3?": "Ans 3"})
            meta2 = run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=p2,
            )
            self.assertEqual(p2.calls, ["Q3?"])
            self.assertEqual(meta2["checkpoint_summary"]["skipped_valid_checkpoints"], 2)
            self.assertEqual(meta2["checkpoint_summary"]["newly_completed"], 1)

            ans_df = pd.read_csv(out_dir / "run.csv")
            self.assertEqual(ans_df["question_id"].tolist(), ["ts2_q_001", "ts2_q_002", "ts2_q_003"])
            self.assertEqual(ans_df["answer"].tolist(), ["Ans 1", "Ans 2", "Ans 3"])

            prov_df = pd.read_csv(out_dir / "run_provenance.csv")
            self.assertEqual(len(prov_df), 6)  # 3 questions * 2 passages
            self.assertEqual(prov_df["chunk_id"].iloc[0], "doc_1__chunk_00001")

    def test_04_05_failed_empty_and_truncated_not_checkpointed(self) -> None:
        """Covers: 4) failed question not marked successful, 5) empty answer not marked successful."""
        qdf, embs = _make_questions(3)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            provider = _MockProvider(
                {
                    "Q1?": OllamaTimeoutError("timeout"),
                    "Q2?": ("   ", "stop"),  # empty answer
                    "Q3?": ("Truncated ans", "length"),  # truncated
                }
            )
            meta = run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=provider,
            )
            self.assertEqual(meta["num_succeeded"], 0)
            self.assertEqual(meta["num_failed"], 3)
            for qid in ("ts2_q_001", "ts2_q_002", "ts2_q_003"):
                self.assertFalse((out_dir / "checkpoints" / f"{qid}.json").exists())
            err_df = pd.read_csv(out_dir / "run_errors.csv")
            self.assertEqual(len(err_df), 3)

    def test_06_invalid_malformed_checkpoint_regenerated(self) -> None:
        """Covers: 6) invalid or malformed checkpoint handling."""
        qdf, embs = _make_questions(1)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            ckpt_dir = out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "ts2_q_001.json").write_text("{corrupt json", encoding="utf-8")

            provider = _MockProvider({"Q1?": "Recovered answer"})
            meta = run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=provider,
            )
            self.assertEqual(meta["checkpoint_summary"]["invalid_checkpoints_regenerated"], 1)
            self.assertEqual(meta["checkpoint_summary"]["newly_completed"], 1)
            ans_df = pd.read_csv(out_dir / "run.csv")
            self.assertEqual(ans_df["answer"].iloc[0], "Recovered answer")

    def test_07_config_mismatch_rejected(self) -> None:
        """Covers: 7) configuration mismatch rejection."""
        qdf, embs = _make_questions(1)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            p = _MockProvider({"Q1?": "Ans 1"})
            run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                retrieval_method="mmr",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=p,
            )
            # Attempting to resume with a different retrieval_method or model must fail
            with self.assertRaises(CheckpointConfigMismatchError):
                run_generation_batch(
                    repo_root=REPO_ROOT,
                    model_name="qwen2.5:3b",
                    retrieval_method="cosine",
                    output_dir=out_dir,
                    file_prefix="run",
                    questions_df_override=qdf,
                    query_embeddings_override=embs,
                    builder_override=self.builder,
                    provider_override=p,
                )

    def test_08_09_duplicate_prevention_and_atomic_write(self) -> None:
        """Covers: 8) duplicate question prevention, 9) atomic checkpoint persistence."""
        qdf, embs = _make_questions(2)
        dup_qdf = pd.concat([qdf, qdf.iloc[[0]]], ignore_index=True)
        dup_embs = np.vstack([embs, embs[:1]])
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            p = _MockProvider({"Q1?": "Ans 1", "Q2?": "Ans 2"})
            run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=dup_qdf,
                query_embeddings_override=dup_embs,
                builder_override=self.builder,
                provider_override=p,
            )
            ans_df = pd.read_csv(out_dir / "run.csv")
            self.assertEqual(len(ans_df), 2)
            self.assertEqual(ans_df["question_id"].nunique(), 2)

            # Verify atomic_write_json leaves no .tmp file behind
            target = out_dir / "atomic_test.json"
            atomic_write_json(target, {"ok": True})
            self.assertTrue(target.is_file())
            self.assertFalse(target.with_suffix(".json.tmp").exists())

    def test_12_interrupted_batch_recovery(self) -> None:
        """Covers: 12) mid-batch KeyboardInterrupt leaves completed checkpoints reusable."""
        qdf, embs = _make_questions(3)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            p_interrupt = _MockProvider(
                {
                    "Q1?": "Ans 1 before crash",
                    "Q2?": KeyboardInterrupt("simulated crash"),
                    "Q3?": "Ans 3",
                }
            )
            with self.assertRaises(KeyboardInterrupt):
                run_generation_batch(
                    repo_root=REPO_ROOT,
                    model_name="qwen2.5:3b",
                    output_dir=out_dir,
                    file_prefix="run",
                    questions_df_override=qdf,
                    query_embeddings_override=embs,
                    builder_override=self.builder,
                    provider_override=p_interrupt,
                )
            # Q1 checkpoint was already persisted atomically before Q2 crashed
            self.assertTrue((out_dir / "checkpoints" / "ts2_q_001.json").is_file())
            self.assertFalse((out_dir / "checkpoints" / "ts2_q_002.json").exists())

            # Resume recovers Q1 from checkpoint and completes Q2 & Q3
            p_resume = _MockProvider({"Q1?": "SHOULD_NOT_CALL", "Q2?": "Ans 2", "Q3?": "Ans 3"})
            meta = run_generation_batch(
                repo_root=REPO_ROOT,
                model_name="qwen2.5:3b",
                output_dir=out_dir,
                file_prefix="run",
                questions_df_override=qdf,
                query_embeddings_override=embs,
                builder_override=self.builder,
                provider_override=p_resume,
            )
            self.assertEqual(p_resume.calls, ["Q2?", "Q3?"])
            self.assertEqual(meta["checkpoint_summary"]["skipped_valid_checkpoints"], 1)
            self.assertEqual(meta["checkpoint_summary"]["newly_completed"], 2)
            ans_df = pd.read_csv(out_dir / "run.csv")
            self.assertEqual(ans_df["answer"].tolist(), ["Ans 1 before crash", "Ans 2", "Ans 3"])

    def test_13_all_six_fingerprint_identity_mismatches(self) -> None:
        """Covers hardening tests 1-6: model_digest, prompt_content_hash,
        dataset_content_hash, retrieval_index_identity, embedding_model_revision, provider."""
        base = dict(
            dataset_name="test_set_2",
            dataset_content_hash="ds_hash_1",
            retrieval_method="mmr",
            context_top_k=2,
            retrieval_index_identity="idx_id_1",
            embedding_model_revision="rev_1",
            prompt_name="original_stage2_rag",
            prompt_version="1.0",
            prompt_content_hash="prompt_hash_1",
            provider="ollama",
            model_name="qwen2.5:3b",
            model_digest="digest_1",
            temperature=0.0,
            max_output_tokens=1024,
        )
        base_fp, _ = compute_config_fingerprint(**base)
        for field, alt_val in (
            ("model_digest", "digest_2"),
            ("prompt_content_hash", "prompt_hash_2"),
            ("dataset_content_hash", "ds_hash_2"),
            ("retrieval_index_identity", "idx_id_2"),
            ("embedding_model_revision", "rev_2"),
            ("provider", "other_provider"),
        ):
            modified = dict(base)
            modified[field] = alt_val
            mod_fp, _ = compute_config_fingerprint(**modified)
            self.assertNotEqual(base_fp, mod_fp, f"Fingerprint did not change for {field}")

        # Missing required identity must raise ValueError clearly
        with self.assertRaises(ValueError):
            bad = dict(base)
            bad["model_digest"] = ""
            compute_config_fingerprint(**bad)

    def test_14_provenance_and_completion_reason_strict_validation(self) -> None:
        """Covers hardening tests 7-11: empty provenance, 1-record provenance,
        provenance question_id mismatch, invalid completion reasons, and valid 2-record acceptance."""
        valid_rec = {
            "question_id": "ts2_q_001",
            "config_fingerprint": "fp_abc",
            "answer": "Complete legal answer.",
            "retrieval_method": "mmr",
            "context_top_k": 2,
            "generation_status": "ok",
            "done_reason": "stop",
            "provenance": [
                {"question_id": "ts2_q_001", "rank": 1, "chunk_id": "doc_1__chunk_00001", "source_filename": "doc_1.txt"},
                {"question_id": "ts2_q_001", "rank": 2, "chunk_id": "doc_2__chunk_00002", "source_filename": "doc_2.txt"},
            ],
        }
        # 11. Valid 2-record naturally completed checkpoint accepted
        self.assertTrue(
            is_record_complete_success(valid_rec, expected_top_k=2, expected_question_id="ts2_q_001", expected_retrieval_method="mmr")
        )

        # 7. Empty provenance rejected
        r_empty = dict(valid_rec, provenance=[])
        self.assertFalse(is_record_complete_success(r_empty, expected_top_k=2, expected_question_id="ts2_q_001"))

        # 8. One-record provenance rejected when top_k=2
        r_one = dict(valid_rec, provenance=valid_rec["provenance"][:1])
        self.assertFalse(is_record_complete_success(r_one, expected_top_k=2, expected_question_id="ts2_q_001"))

        # 9. Provenance question_id mismatch rejected
        r_qid_bad = dict(
            valid_rec,
            provenance=[
                dict(valid_rec["provenance"][0], question_id="ts2_q_999"),
                valid_rec["provenance"][1],
            ],
        )
        self.assertFalse(is_record_complete_success(r_qid_bad, expected_top_k=2, expected_question_id="ts2_q_001"))

        # 10. Invalid completion reasons rejected (length, empty, missing, other)
        for bad_reason in ("length", "", None, "error"):
            r_bad = dict(valid_rec, done_reason=bad_reason)
            self.assertFalse(is_record_complete_success(r_bad, expected_top_k=2, expected_question_id="ts2_q_001"))

        # Also verify validate_checkpoint_file accepts valid and rejects provenance qid mismatch
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ts2_q_001.json"
            atomic_write_json(p_ok, valid_rec)
            ok, data, reason = validate_checkpoint_file(p_ok, "ts2_q_001", "fp_abc", expected_top_k=2, expected_retrieval_method="mmr")
            self.assertTrue(ok)
            self.assertEqual(reason, "valid")

            p_bad = Path(td) / "ts2_q_001_bad.json"
            atomic_write_json(p_bad, r_qid_bad)
            ok2, _, reason2 = validate_checkpoint_file(p_bad, "ts2_q_001", "fp_abc", expected_top_k=2, expected_retrieval_method="mmr")
            self.assertFalse(ok2)
            self.assertEqual(reason2, "provenance_invalid_or_qid_mismatch")


if __name__ == "__main__":
    unittest.main()
