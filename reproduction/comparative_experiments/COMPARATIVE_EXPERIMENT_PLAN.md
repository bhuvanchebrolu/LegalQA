# AILQA — Comparative RAG Experiment Plan (2 × 2 Retrieval × Context Size)

> **Status**: Phase 1 Audit & Plan Complete — awaiting explicit approval before executing smoke tests or the 400-generation comparative run.

---

## 1. Research Objective & Experiment Matrix
Isolate the effects of **retrieval strategy** (`cosine` vs. `mmr`) and **context size** (`top_k = 2` vs. `top_k = 5`) on downstream local-LLM answer generation (`qwen2.5:3b`) over all 100 Test Set 2 legal questions.

| Experiment | Retrieval Strategy | Context `top_k` | Generation Output Directory | Evaluation Output Directory |
| :--- | :--- | ---: | :--- | :--- |
| **E1** | `cosine` | 2 | `reproduction/results/qa_pipeline/comparative/cosine_top2/` | `reproduction/results/qa_pipeline/comparative/evaluation/cosine_top2/` |
| **E2** | `cosine` | 5 | `reproduction/results/qa_pipeline/comparative/cosine_top5/` | `reproduction/results/qa_pipeline/comparative/evaluation/cosine_top5/` |
| **E3** | `mmr` | 2 | `reproduction/results/qa_pipeline/comparative/mmr_top2/` | `reproduction/results/qa_pipeline/comparative/evaluation/mmr_top2/` |
| **E4** | `mmr` | 5 | `reproduction/results/qa_pipeline/comparative/mmr_top5/` | `reproduction/results/qa_pipeline/comparative/evaluation/mmr_top5/` |

*(Note: E3 runs independently in its own directory with fresh checkpoints rather than reusing frozen baseline checkpoints, also providing a direct reproducibility check against the frozen baseline.)*

---

## 2. Controlled Variables (Identical Across E1–E4)
- **Dataset**: Test Set 2 (`100` questions, `ts2_q_001`–`ts2_q_100`, `Test Set 2/test_questions_100.csv`).
- **Corpus & Index**: `7,221` docs, `130,085` chunks, ChromaDB `ailqa_full_corpus_exp_d` (read-only).
- **Embeddings**: `mixedbread-ai/mxbai-embed-large-v1` (pinned revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`, 1024-dim float32, cached query embeddings reused).
- **MMR Parameters**: `mmr_fetch_k = 20`, `mmr_lambda = 0.5` (existing defaults in `qa_context_builder.py` / `pilot_indexing.py`).
- **LLM**: `qwen2.5:3b` via Ollama `0.40.21` (`http://localhost:11434/api/chat`), exact digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
- **Prompt**: `original_stage2_rag` v1.0 (`prompt_content_hash`: `de1c927ea4772d7c...`), passages joined by `"\n"`, zero metadata in prompt.
- **Generation**: `temperature = 0.0`, `max_output_tokens = 1024`, `timeout = 180s`, `retries = 0`, checkpoint schema `v2.0`.
- **Evaluation**: Validated `evaluate_qa_answers.py` (ROUGE-1/2/L F1, Corpus BLEU smoothed `method1`, Sentence BLEU smoothed, corrected METEOR, MPNet `all-mpnet-base-v2` revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`).

---

## 3. Code Audit: Reusable Components & Minimal New Code
All 7 core capabilities already exist and are tested:
1. `full_corpus_retrieval.py`: `load_benchmark_dataset`, `get_or_compute_query_embeddings`, `connect_full_corpus_collection`.
2. `qa_context_builder.py`: `QAContextBuilder` supports `cosine`/`mmr` × `top_k` ∈ `{2, 5}` with separate provenance.
3. `llm_provider.py`: `OllamaProvider` with digest verification, `/api/chat`, timeout/error handling.
4. `qa_prompts.py`: `original_stage2_rag` v1.0 (frozen).
5. `qa_generation.py`: `run_generation_batch` supports isolated `output_dir`, v2.0 fingerprinting, atomic per-question checkpoints, and safe resume.
6. `evaluate_qa_answers.py`: `run_automated_qa_evaluation` supports arbitrary `generated_csv`/`provenance_csv`/`output_dir`.

**Minimal new code needed (no edits to existing frozen modules)**:
- `reproduction/src/run_comparative_experiments.py`: Thin orchestrator running smoke tests (`limit=5`) and full runs (`limit=None`) across E1–E4 + per-config evaluation.
- `reproduction/src/compare_comparative_results.py`: Generates `COMPARATIVE_RESULTS.csv`, `CATEGORY_COMPARISON.csv`, `PAIRED_STATISTICAL_TESTS.csv` (paired bootstrap 95% CIs, Wilcoxon signed-rank, paired t-tests, Holm-Bonferroni correction across the 4 primary contrasts), and `COMPARATIVE_EXPERIMENT_REPORT.md`.

---

## 4. Execution Order, Storage & Runtime Estimates
1. **Smoke Tests (20 generations = 5 questions × 4 configs)** in `reproduction/results/qa_pipeline/comparative/smoke_tests/`:
   - Estimated runtime: **~25–30 minutes** on CPU (top-5 prompts have ~2× prompt tokens vs. top-2, slightly increasing prompt-eval time).
   - Gate: All 4 configs must pass 5/5 retrieval, provenance, digest, and provider checks before proceeding.
2. **Full 2 × 2 Execution (400 generations = 100 questions × 4 configs)**:
   - Sequential order: **E1 (`cosine_top2`) → E2 (`cosine_top5`) → E3 (`mmr_top2`) → E4 (`mmr_top5`)**.
   - Estimated runtime on CPU-only hardware (based on baseline `1h 58m` for 100 top-2 questions):
     - `top_k = 2` configs (E1, E3): **~2.0 hours each** (~4.0 hours total)
     - `top_k = 5` configs (E2, E4): **~2.5–3.0 hours each** (~5.0–6.0 hours total, due to longer prompt evaluation)
     - **Total estimated wall-clock runtime**: **~9–10 hours** across all 400 generations (fully resumable per-question via v2.0 atomic checkpoints).
3. **Automated Evaluation & Statistical Analysis**:
   - ~2 minutes per config (~8 minutes total on CPU for MPNet + lexical metrics).
4. **Expected Storage**:
   - ~5–10 MB total for all 400 JSON checkpoints, CSVs, provenance files, and evaluation reports (negligible disk impact).

---

## 5. Baseline Protection & Integrity Verification
- Baseline SHA-256 hashes and ChromaDB metadata are recorded in `reproduction/comparative_experiments/baseline_integrity_hashes.json` before any comparative execution and will be re-verified afterward.
- Protected paths (strictly read-only): `qwen2_5_3b_full_test_set_2/`, `evaluation/automated/`, `INDEPENDENT_METRIC_VALIDATION.md`, `ailqa_full_corpus_exp_d` (`130,085` chunks), and all original repository files.
