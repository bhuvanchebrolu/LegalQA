# AILQA — Qwen2.5-3B Five-Question Confirmation Report

> **Classification**: Local-model reproduction variant confirmation (`qwen2.5:3b` via Ollama 0.40.21). Not an exact reproduction of the original paper's API-based LLM experiments (`Mixtral-8x7B`, `Llama3-70B`, `GPT-3.5-Turbo`).

## 1. Configuration & Model Digest
- **Model**: `qwen2.5:3b` (digest: `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`)
- **Endpoint**: `http://localhost:11434/api/chat`
- **Dataset**: Test Set 2 (`ts2_q_001` through `ts2_q_005`)
- **Retrieval**: MMR, `top_k = 2` (reused cached query embeddings; `ailqa_full_corpus_exp_d`)
- **Prompt**: `original_stage2_rag` v1.0 (exact verbatim Cell 12 prompt)
- **Generation**: `temperature = 0.0`, `max_output_tokens = 1024`, `timeout = 180s`, `retries = 0`

## 2. Per-Question Results & Completeness Inspection
| Question ID | Status | `done_reason` | Prompt Tokens | Output Tokens | Answer Chars | Latency (s) | Completeness |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `ts2_q_001` | `ok` | `stop` | 548 | 389 | 1,970 | 73.354 | Complete (no truncation) |
| `ts2_q_002` | `ok` | `stop` | 311 | 346 | 1,735 | 45.652 | Complete (no truncation) |
| `ts2_q_003` | `ok` | `stop` | 683 | 377 | 1,987 | 58.602 | Complete (no truncation) |
| `ts2_q_004` | `ok` | `stop` | 617 | 240 | 1,138 | 43.140 | Complete (no truncation) |
| `ts2_q_005` | `ok` | `stop` | 773 | 547 | 2,697 | 68.157 | Complete (no truncation) |

## 3. Summary Rates & Latency
- **Total elapsed time**: `306.542s` (~5.11 min)
- **Average per-question generation latency**: `57.781s` (range: `43.140s`–`73.354s`)
- **Empty-answer rate**: `0 / 5` (`0%`)
- **Timeout rate**: `0 / 5` (`0%`)
- **Truncation rate**: `0 / 5` (`0%`)
- **Errors**: `0` (`qwen2_5_3b_confirmation_errors.csv` contains header only)

## 4. Preservation & Integrity Validation
- All 5 question IDs (`ts2_q_001`–`ts2_q_005`) represented once in `qwen2_5_3b_confirmation.csv`.
- All 10 provenance rows (`5 × 2`) retained in `qwen2_5_3b_confirmation_provenance.csv`.
- ChromaDB collection `ailqa_full_corpus_exp_d` count: **`130,085` before and `130,085` after**.
- Original repository, notebooks, prompts, `qwen3:4b`, and prior outputs remain untouched.

## 5. Recommendation
**Proceed to the full 100-question Test Set 2 experiment with `qwen2.5:3b`** (estimated runtime: ~95–100 minutes on CPU-only hardware; checkpointing/resume recommended before launching the 100-question batch).
