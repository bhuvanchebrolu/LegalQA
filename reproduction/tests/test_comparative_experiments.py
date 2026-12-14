"""
Automated offline tests for comparative experiment isolation, checkpoint
isolation, fingerprint validation, baseline protection, and paired corpus
BLEU bootstrap resampling.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from compare_comparative_results import paired_corpus_bleu_bootstrap  # noqa: E402
from evaluate_qa_answers import configure_nltk_data  # noqa: E402
from qa_generation import compute_config_fingerprint  # noqa: E402
from run_comparative_experiments import (  # noqa: E402
    COMPARATIVE_CONFIGS,
    get_experiment_output_dir,
    verify_baseline_integrity,
)


class TestComparativeExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_nltk_data(REPO_ROOT / "reproduction" / "nltk_data")

    def test_01_configuration_and_smoke_directory_isolation(self) -> None:
        baseline_dir = (
            REPO_ROOT / "reproduction" / "results" / "qa_pipeline" / "generation" / "qwen2_5_3b_full_test_set_2"
        )
        smoke_dirs = [get_experiment_output_dir(REPO_ROOT, c["name"], "smoke") for c in COMPARATIVE_CONFIGS]
        full_dirs = [get_experiment_output_dir(REPO_ROOT, c["name"], "full") for c in COMPARATIVE_CONFIGS]

        # All 4 smoke dirs and all 4 full dirs are mutually distinct and never touch baseline
        all_dirs = smoke_dirs + full_dirs + [baseline_dir]
        self.assertEqual(len(set(all_dirs)), 9)
        for sd in smoke_dirs:
            self.assertIn("smoke_tests", str(sd))
        for fd in full_dirs:
            self.assertNotIn("smoke_tests", str(fd))

    def test_02_distinct_v2_fingerprints_across_2x2_configs(self) -> None:
        fps = set()
        for c in COMPARATIVE_CONFIGS:
            fp, _ = compute_config_fingerprint(
                dataset_name="test_set_2",
                dataset_content_hash="ds_hash",
                retrieval_method=c["retrieval_method"],
                context_top_k=c["top_k"],
                retrieval_index_identity="idx_hash",
                embedding_model_revision="rev_1",
                prompt_name="original_stage2_rag",
                prompt_version="1.0",
                prompt_content_hash="prompt_hash",
                provider="OllamaProvider",
                model_name="qwen2.5:3b",
                model_digest="digest_1",
                temperature=0.0,
                max_output_tokens=1024,
            )
            fps.add(fp)
        self.assertEqual(len(fps), 4)

    def test_03_baseline_integrity_verification_passes(self) -> None:
        rep = verify_baseline_integrity(REPO_ROOT)
        self.assertTrue(rep["valid"])
        self.assertEqual(rep["chroma_count"], 130085)
        self.assertEqual(rep["verified_files"], 8)

    def test_04_paired_corpus_bleu_bootstrap_deterministic(self) -> None:
        refs = [
            "Anticipatory bail is pre arrest bail under Indian law.",
            "Cyber crime is punishable under the Information Technology Act.",
            "Juvenile Justice Act protects children in conflict with law.",
        ]
        hyps_a = [
            "Anticipatory bail is pre arrest bail.",
            "Cyber crime is under IT Act.",
            "Juvenile Act protects children.",
        ]
        hyps_b = list(refs)  # exact match -> higher BLEU
        r1 = paired_corpus_bleu_bootstrap(refs, hyps_a, hyps_b, n_resamples=200, seed=42)
        r2 = paired_corpus_bleu_bootstrap(refs, hyps_a, hyps_b, n_resamples=200, seed=42)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["diff_b_minus_a"], 0.0)
        self.assertGreater(r1["ci_95_lo"], 0.0)


if __name__ == "__main__":
    unittest.main()
