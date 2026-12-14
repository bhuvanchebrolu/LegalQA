# AILQA — 2 × 2 Comparative RAG Experiment Report (`qwen2.5:3b`)

> **Classification**: Controlled local-model comparative reproduction (`qwen2.5:3b`, Ollama `0.40.21`, CPU-only) studying retrieval strategy (`cosine` vs. `mmr`) and context size (`top_k = 2` vs. `top_k = 5`) on Test Set 2 (100 legal questions). Distinct from the frozen baseline (`qwen2_5_3b_full_test_set_2/`) and not an exact reproduction of the original paper's API-based LLMs. Automated text metrics do **not** establish legal correctness.

---

## 1. Research Objective & Experiment Matrix
Evaluate how retrieval strategy (`cosine` vs. `mmr`) and context size (`top_k = 2` vs. `top_k = 5`) affect downstream answer generation under strictly controlled conditions.

| Experiment | Retrieval | `top_k` | Generation Dir | Valid / Total | Excluded |
| :--- | :--- | ---: | :--- | :---: | ---: |
| **E1** | `cosine` | 2 | `reproduction/results/qa_pipeline/comparative/cosine_top2/` | **100 / 100** | 0 |
| **E2** | `cosine` | 5 | `reproduction/results/qa_pipeline/comparative/cosine_top5/` | **100 / 100** | 0 |
| **E3** | `mmr` | 2 | `reproduction/results/qa_pipeline/comparative/mmr_top2/` | **98 / 100** | 2 |
| **E4** | `mmr` | 5 | `reproduction/results/qa_pipeline/comparative/mmr_top5/` | **96 / 100** | 4 |

---

## 2. Controlled Variables & Implementation Details
- **Corpus & Index**: `7,221` docs, `130,085` chunks, ChromaDB `ailqa_full_corpus_exp_d` (cosine distance, read-only).
- **Embeddings**: `mixedbread-ai/mxbai-embed-large-v1` (pinned revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`, 1024-dim float32).
- **MMR Parameters**: `mmr_fetch_k = 20`, `mmr_lambda = 0.5`.
- **LLM**: `qwen2.5:3b` via Ollama `0.40.21`, live digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
- **Prompt**: `original_stage2_rag` v1.0 (`prompt_content_hash`: `de1c927ea4772d7c2e7856894bd47d0e0cef0711768627382ed8772d4da3698e`), passages joined by `"\n"`, zero metadata in prompt.
- **Generation**: `temperature = 0.0`, `max_output_tokens = 1024`, `timeout = 180s`, `retries = 0`, atomic `v2.0` per-question checkpoints.
- **Smoke-Test Gate**: All 4 configs passed 5/5 (`20 / 20`, `0` errors, `20m 42s`) in isolated `smoke_tests/` directories prior to full execution.

---

## 3. Overall Metric Comparison (`COMPARATIVE_RESULTS.csv`)
| Config | Valid `n` | Mean Words | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Corpus BLEU | Sent. BLEU | METEOR (corr.) | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** `cosine_top2` | 100 | 332.6 | `0.1977 ± 0.1271` | `0.0475 ± 0.0436` | `0.1141 ± 0.0580` | `0.0195` | `0.0175 ± 0.0246` | `0.2169 ± 0.0755` | `0.5991 ± 0.1803` |
| **E2** `cosine_top5` | 100 | 334.3 | `0.1934 ± 0.1228` | `0.0461 ± 0.0409` | `0.1131 ± 0.0559` | `0.0183` | `0.0169 ± 0.0234` | `0.2148 ± 0.0754` | `0.6009 ± 0.1759` |
| **E3** `mmr_top2` | 98 | 331.1 | `0.1882 ± 0.1226` | `0.0462 ± 0.0432` | `0.1122 ± 0.0555` | `0.0193` | `0.0171 ± 0.0251` | `0.2120 ± 0.0736` | `0.6072 ± 0.1665` |
| **E4** `mmr_top5` | 96 | 332.3 | `0.1939 ± 0.1249` | `0.0469 ± 0.0448` | `0.1111 ± 0.0551` | `0.0204` | `0.0182 ± 0.0274` | `0.2084 ± 0.0749` | `0.6081 ± 0.1649` |

*(Full category-wise breakdown across all 5 legal categories is exported in `CATEGORY_COMPARISON.csv`.)*

---

## 4. Paired Statistical Comparisons (`PAIRED_STATISTICAL_TESTS.csv`)
Across all 4 primary contrasts (`cosine_top2` vs `mmr_top2`, `cosine_top5` vs `mmr_top5`, `cosine_top2` vs `cosine_top5`, `mmr_top2` vs `mmr_top5`) and all 7 metrics (28 paired tests total, using 10,000 paired bootstrap resamples + Wilcoxon signed-rank + paired t-test for per-question metrics, 2,000 paired corpus-BLEU bootstrap resamples for `corpus_bleu_smoothed`, and Holm-Bonferroni correction per metric):

- **Zero statistically significant differences were observed (`p_holm >= 0.2129` across all 28 tests).**
- **Cosine vs. MMR at top-2 (`n = 98`)**:
  - ROUGE-1: `diff = -0.0090`, 95% CI `[-0.0174, -0.0009]`, `p_raw = 0.0532`, `p_holm = 0.2129` (not significant).
  - MPNet Sim: `diff = +0.0074`, 95% CI `[-0.0092, +0.0243]`, `p_raw = 0.3358`, `p_holm = 1.0000`.
  - Corpus BLEU: `diff = -0.0004`, 95% CI `[-0.0022, +0.0016]`, `p_raw = 0.6840`, `p_holm = 1.0000`.
- **Cosine vs. MMR at top-5 (`n = 96`)**:
  - MPNet Sim: `diff = +0.0063`, 95% CI `[-0.0080, +0.0214]`, `p_holm = 1.0000`.
  - Corpus BLEU: `diff = +0.0017`, 95% CI `[-0.0018, +0.0058]`, `p_holm = 1.0000`.
- **Top-2 vs. Top-5 (`cosine` `n = 100`, `mmr` `n = 95`)**:
  - All 95% bootstrap CIs include `0.0` and all `p_holm >= 0.5735`.

---

## 5. Integrity Verification & Preservation Checks
- **Pre- and Post-Execution Baseline Integrity**: `valid: True` — all **8 / 8** frozen baseline SHA-256 hashes in `baseline_integrity_hashes.json` remained byte-for-byte identical.
- **ChromaDB `ailqa_full_corpus_exp_d`**: **`130,085` chunks** before and after; metadata unchanged.
- **Original repository, notebooks, datasets, and `original_stage2_rag` v1.0**: Untouched.
- **Checkpoint/Resume Verification**: Cleanly paused at `151 / 400` and resumed seamlessly with zero corrupted or duplicated checkpoints.

---

## 6. Limitations & Evidence-Supported Conclusions
1. **No statistically supported superiority**: Under `qwen2.5:3b` and `original_stage2_rag` v1.0, neither retrieval strategy (`cosine` vs. `mmr`) nor context size (`top_k = 2` vs. `top_k = 5`) produces a statistically significant difference on automated lexical or semantic metrics after Holm-Bonferroni correction.
2. **Operational trade-off**: `top_k = 2` uses ~2.4× fewer prompt tokens and runs faster than `top_k = 5` without measurable loss in automated scores; `cosine` achieved `100 / 100` valid completions at both `top_k = 2` and `top_k = 5`, whereas `mmr` had `2` (`top_k = 2`) and `4` (`top_k = 5`) incomplete/excluded generations.
3. **Threats to validity**: Automated overlap with short scraped Test Set 2 reference answers (~3.8× shorter than generated answers) does not measure legal accuracy, citation faithfulness, or hallucination rate; human legal evaluation remains required for legal-quality conclusions.
