# AILQA — Full Test Set 2 QA Generation Report (`qwen2.5:3b`)

> **Classification**: Local-model reproduction variant using `qwen2.5:3b` via Ollama `0.40.21` (CPU-only). Not an exact reproduction of the original paper's API-based LLM experiments (`Mixtral-8x7B`, `Llama3-70B`, `GPT-3.5-Turbo`). Legal answer quality is **not** evaluated in this report.

## 1. Experiment Configuration & Preflight Validation
- **Dataset**: Test Set 2 (`100` unique questions, `ts2_q_001`–`ts2_q_100`, `dataset_content_hash`: `25aea7be44fc031c...`)
- **Model**: `qwen2.5:3b` (live digest: `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`)
- **Provider**: Ollama `0.40.21` (`http://localhost:11434/api/chat`)
- **Retrieval**: MMR, `top_k = 2`, ChromaDB `ailqa_full_corpus_exp_d` (`130,085` chunks), pinned `mxbai-embed-large-v1` revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`, query embedding cache hit: `True`
- **Prompt**: `original_stage2_rag` v1.0 (`prompt_content_hash`: `de1c927ea4772d7c...`)
- **Generation**: `temperature = 0.0`, `max_output_tokens = 1024`, `timeout = 180s`, `retries = 0`
- **Checkpoint Schema**: `v2.0` (`config_fingerprint`: `1f18f0f1d43e6b8bb2e5f40a210a4fcfae354378847f4068d4d61b05c9936f7b`)

## 2. Execution & Status Summary
| Metric | Value |
| :--- | ---: |
| Total questions processed | 100 |
| **Succeeded (valid v2.0 checkpoint, `done_reason == "stop"`)** | **99** |
| **Failed / Incomplete (`done_reason == "length"`)** | **1** (`ts2_q_066`) |
| Empty answers | 0 |
| Timeouts (`> 180s`) | 0 |
| Provider / HTTP errors | 0 |
| Validated checkpoint files persisted | 99 |
| Provenance rows (`2` per question) | 200 |

## 3. Latency, Token & Answer-Length Statistics
- **Total wall-clock elapsed time**: `7,087.907s` (`1h 58m 08s`)
- **Per-question generation latency (s)**: min `28.473`, median `64.903`, mean `68.368`, max `143.957`
- **Prompt tokens**: total `78,855` (mean `788.6` / question)
- **Output tokens**: total `41,136` (mean `411.4` / question)
- **Answer length (chars, 99 naturally completed)**: min `636`, median `1,994`, mean `2,068.8`, max `3,920`

## 4. Anomaly / Failure Detail
- **`ts2_q_066`**: Reached `max_output_tokens = 1024` (`done_reason = "length"`, `eval_count = 1024`, `134.378s`). Per v2.0 checkpoint rules, it was **not** marked as a valid completed checkpoint and was recorded in `qwen2_5_3b_full_test_set_2_errors.csv`.

## 5. Final 12-Point Integrity & Preservation Verification
- `100` unique question IDs in exact original order (`ts2_q_001`–`ts2_q_100`), zero duplicates.
- All `99` valid checkpoints have non-empty answers, `done_reason == "stop"`, and `2` valid provenance records each (`200` total provenance rows).
- Zero hidden reasoning traces exported.
- ChromaDB `ailqa_full_corpus_exp_d` count: **`130,085` before and `130,085` after**.
- Original repository, notebooks, datasets, `original_stage2_rag` v1.0, and prior experiment outputs remain untouched.
