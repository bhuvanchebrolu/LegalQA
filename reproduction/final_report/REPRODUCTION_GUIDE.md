# AILQA Local RAG Pipeline — Reproduction Guide

All commands below are derived directly from the actual CLI implementations in `D:\legalQA\AILQA\reproduction\src\`. Run all commands from `D:\legalQA\AILQA` using PowerShell.

---

## 1. Environment & Software Requirements
- **OS / Hardware**: Windows, CPU-only, 16 GB RAM.
- **Python**: `3.11.9` virtual environment at `reproduction\venv\`.
- **Key Verified Packages** (`reproduction\venv`):
  - `torch 2.15.0+cpu`, `chromadb 1.5.9`, `sentence-transformers 6.3.0`
  - `nltk 3.10.4` (local corpora under `reproduction\nltk_data\`: `wordnet`, `punkt_tab`, `omw-1.4`)
  - `rouge-score 0.1.2`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `pandas`, `numpy`
- **Local Model Caches**:
  - `mixedbread-ai/mxbai-embed-large-v1` (pinned revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`)
  - `sentence-transformers/all-mpnet-base-v2` (cached under `reproduction\model_cache\`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`)
- **Ollama**: `0.40.21` running at `http://localhost:11434` (`OLLAMA_MODELS=D:\OllamaModels`) with `qwen2.5:3b` (digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`).

---

## 2. Corpus Embedding & ChromaDB Setup (GPU Handoff vs. Local CPU)
- **Requires GPU Handoff Package** (`reproduction/gpu_handoff/`): Full-corpus embedding of all `130,085` chunks (`7,221` docs in `Dataset_For_Context/`) was generated on GPU via `prepare_gpu_package.py` → `gpu_embed_runner.py` and imported locally on CPU via `import_gpu_embeddings.py` into `reproduction/vector_db/full_corpus/ailqa_full_corpus_exp_d` (collection `ailqa_full_corpus_exp_d`, cosine distance, `130,085` chunks).
- **Runs Locally on CPU**: All retrieval, context construction, QA generation, automated evaluation, comparative experiments, and audits run 100% locally on CPU against the persisted ChromaDB collection.

---

## 3. Exact CLI Commands

### A. Full-Corpus Retrieval (`full_corpus_retrieval.py`)
```powershell
reproduction\venv\Scripts\python.exe reproduction\src\full_corpus_retrieval.py `
  --dataset test_set_2 --method both --top-k 5
```

### B. Annotation-Independent Retrieval Evaluation (`automated_retrieval_evaluation.py`)
```powershell
reproduction\venv\Scripts\python.exe reproduction\src\automated_retrieval_evaluation.py
```

### C. QA Context Construction (`qa_context_builder.py`)
```powershell
reproduction\venv\Scripts\python.exe reproduction\src\qa_context_builder.py `
  --dataset test_set_2 --method both --top-k 2 --limit 5
```

### D. Single-Configuration QA Generation (`qa_generation.py`)
```powershell
reproduction\venv\Scripts\python.exe reproduction\src\qa_generation.py `
  --dataset test_set_2 --method mmr --top-k 2 --prompt original_stage2_rag `
  --model qwen2.5:3b --temperature 0.0 --max-tokens 1024 --limit 5 `
  --file-prefix my_run --run-label my_run `
  --output-dir reproduction\results\qa_pipeline\generation\my_run
```
- **Resume behavior**: Enabled by default (`resume=True`). Re-running with the same `--output-dir` validates the `v2.0` fingerprint in `checkpoints/_experiment_config.json`, skips valid completed `checkpoints/ts2_q_*.json` files, and processes only missing/invalid questions. Pass `--no-resume` only to ignore existing checkpoints.

### E. Automated Answer Evaluation (`evaluate_qa_answers.py`)
```powershell
reproduction\venv\Scripts\python.exe reproduction\src\evaluate_qa_answers.py
```

### F. Comparative 2 × 2 Experiments (`run_comparative_experiments.py` & `compare_comparative_results.py`)
```powershell
# 5-question smoke tests (20 generations, isolated under comparative/smoke_tests/)
reproduction\venv\Scripts\python.exe reproduction\src\run_comparative_experiments.py --mode smoke

# Full 2x2 comparative runs + per-config automated evaluation (400 generations, resumable)
reproduction\venv\Scripts\python.exe reproduction\src\run_comparative_experiments.py --mode full --run-eval

# Independent final audit (read-only)
reproduction\venv\Scripts\python.exe reproduction\comparative_experiments\audit\run_final_comparative_audit.py
```

### G. Unit & Regression Test Suites
```powershell
reproduction\venv\Scripts\python.exe -m unittest `
  reproduction\tests\test_evaluate_qa_answers.py `
  reproduction\tests\test_qa_checkpoint_resume.py `
  reproduction\tests\test_qa_generation.py `
  reproduction\tests\test_llm_provider.py `
  reproduction\tests\test_qa_context_builder.py `
  reproduction\tests\test_comparative_experiments.py -v
```

---

## 4. Output Directory Structure & Integrity Checks
- `reproduction/results/qa_pipeline/generation/qwen2_5_3b_full_test_set_2/` — Frozen baseline (`99/100` valid).
- `reproduction/results/qa_pipeline/evaluation/automated/` — Frozen baseline evaluation.
- `reproduction/results/qa_pipeline/comparative/{cosine_top2,cosine_top5,mmr_top2,mmr_top5}/` — Isolated comparative runs + `checkpoints/`.
- `reproduction/results/qa_pipeline/comparative/evaluation/` — Per-config comparative evaluations.
- `reproduction/comparative_experiments/` — Consolidated CSVs, reports, `baseline_integrity_hashes.json`, and `audit/`.
- `reproduction/final_report/` — Final research report, reproduction guide, completion summary, and validation checklist.

---

## 5. Common Failure Conditions
- **`CheckpointConfigMismatchError`**: Attempted to resume in an output directory belonging to a different model, digest, prompt hash, dataset hash, or retrieval config. Use a new `--output-dir`.
- **`OllamaConnectionError`**: Ollama service is not running at `http://localhost:11434`. Start Ollama first.
- **`OllamaTimeoutError` (`>180s`) / `done_reason == "length"`**: Recorded in `*_errors.csv` and excluded from valid checkpoints and evaluation denominators (never coerced to `0.0`).
