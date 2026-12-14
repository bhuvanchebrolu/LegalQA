# AILQA Original Legal Question-Answering (QA) Pipeline Audit

> **Scope**: Read-only audit of the original AILQA repository (`D:\legalQA\AILQA`) to document its exact QA and evaluation implementation and design a reproducible full-corpus QA architecture. No original files were modified, no models were downloaded, and no external APIs were called.

---

## 1. Original Architecture Diagram

The original repository contains **two distinct QA pipeline generations** rather than a single unified script:

```mermaid
flowchart TD
    Q["User Question (Test Set 1: Title+Question / Test Set 2: Question)"]
    E1["Stage 1: OpenAI text-embedding-ada-002"]
    E2["Stage 2: mixedbread-ai/mxbai-embed-large-v1"]
    V1["ChromaDB (CharacterTextSplitter 1000/250)"]
    V2["ChromaDB (mxbai embeddings)"]
    R1["similarity_search (default k=4)"]
    R2["max_marginal_relevance_search (default k=4, fetch_k=20)"]
    C1["LangChain load_qa_chain(chain_type='refine')"]
    C2["Concatenate top-2 passages ONLY (k=0,1) with '\\n'"]
    L1["OpenAI text-davinci-003 (temp=0) [DEPRECATED]"]
    L2["API LLMs: Mixtral-8x7B (HF) / Llama3-70B (Replicate) / GPT-3.5-Turbo (OpenAI) (temp=0.6)"]
    A["Generated Legal Answer CSV"]
    EV["Evaluation: ROUGE-1/2/L, BLEU, METEOR, MPNet Cosine, GPT-4 QA Judge, Manual 1-5 Score"]

    Q --> E1 --> V1 --> R1 --> C1 --> L1 --> A
    Q --> E2 --> V2 --> R2 --> C2 --> L2 --> A
    A --> EV
```

---

## 2. Exact Source-File & Notebook References

| Stage | Original File | Exact Cells / Details |
| :--- | :--- | :--- |
| **Stage 1 QA (Test Set 1)** | `Codes/legal_question_answering.ipynb` | Cells 0–25: `DirectoryLoader`, `CharacterTextSplitter(separator='.', chunk_size=1000, chunk_overlap=250)`, `OpenAIEmbeddings('text-embedding-ada-002')`, `Chroma`, `OpenAI('text-davinci-003', temperature=0)`, `load_qa_chain(..., chain_type='refine')`, `similarity_search(query)`. |
| **Stage 2 QA (Test Set 2 — mxbai)** | `Codes/Codes/lega_qa_new_model_trials.ipynb` | Cells 5–7 (`MyEmbeddings` with `mixedbread-ai/mxbai-embed-large-v1`, no prefix/norm), Cells 11–21 (Mixtral-8x7B via HF `InferenceClient`), Cells 24–36 (Llama3-70B via `replicate.run`, RAG + No-RAG), Cells 40–46 (`gpt-3.5-turbo` via `openai`). |
| **Legacy Open-Source / Instructor Trials** | `Codes/question_answering_trial_opensource_instructor_embedding.ipynb`, `Codes/Legal_GPT_QA_llama2_testing.ipynb` | Early `hkunlp/instructor-large`, `HuggingFaceHub`, and Llama-2 trials. |
| **Lexical & Semantic Metrics** | `Codes/metric.ipynb`, `Codes/Codes/metric.ipynb` | `rouge_score` (ROUGE-1/2/L F1), `nltk` BLEU & METEOR, `sentence-transformers/all-mpnet-base-v2` cosine similarity. |
| **LLM-as-Judge Evaluation** | `Codes/Codes/auto_evaluation.ipynb` | LangChain `load_evaluator("qa", llm=ChatOpenAI(model="gpt-4"))`. |
| **Aggregation & Significance** | `Codes/Codes/average_metric_values.ipynb`, `Codes/Statistical Significance Calculation.ipynb` | Directory-level mean metric aggregation, score histograms, pairwise statistical significance tests. |

---

## 3. Original Prompts & Model Configuration

### 3.1 Stage 1 Prompt (`Codes/legal_question_answering.ipynb`, Cell 16)
```text
Give relevant answer for the question from the sources given in the document specific to India.Give answer like humans.Be interactive while answering.The answer shoudld be complete.If you dont know the answer,just say Sorry,I dont know.
    Question:
```
- **Query formatting (Cell 23)**: `'Title:' + title.strip() + '\n' + 'Question:' + question.strip()`.
- **Context construction**: Handled internally by LangChain `load_qa_chain(llm, chain_type='refine')` over all 4 documents returned by `vectordb.similarity_search(query)`.

### 3.2 Stage 2 RAG Prompt (`Codes/Codes/lega_qa_new_model_trials.ipynb`, Cell 12)
```text
You are an experienced Indian legal consultant with expertise in various cases, legal sections, acts, and terminology. Users will approach you with their legal issues, and your role is to provide concise answers based on the given context. If you are unsure about the answer, simply respond with, "Sorry, I don't know."

Context: {context}

Question: {question}
```
- **Context construction (Cells 18, 25)**: Calls `vectordb.max_marginal_relevance_search(question.strip())`, then concatenates **only the first 2 passages** (`for k in range(2): context += context_docs[k].page_content + '\n'`). No document titles, filenames, or chunk metadata are included.

### 3.3 Stage 2 No-RAG Prompt (`Codes/Codes/lega_qa_new_model_trials.ipynb`, Cell 31)
```text
You are an experienced Indian legal consultant with in-depth knowledge of legal cases, sections, acts, and terminology. Your task is to answer users' legal questions with clear and accurate information. If you don't know the answer to a question, respond with, "Sorry, I don't know."

Question: {question}
```

### 3.4 Original Model & Provider Parameters
| Model | Provider / SDK | Env Var | Parameters | Status |
| :--- | :--- | :--- | :--- | :--- |
| `text-davinci-003` | OpenAI (`langchain.llms.OpenAI`) | `OPENAI_API_KEY` | `temperature=0` | **Deprecated / shut down** |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | HuggingFace (`InferenceClient`) | `HF_TOKEN` | `temperature=0.6`, `max_new_tokens=4000` | API-based |
| `meta/meta-llama-3-70b-instruct` | Replicate (`replicate.run`) | `REPLICATE_API_TOKEN` | `temperature=0.6`, `top_k=50`, `top_p=0.9`, `max_tokens=1024`, `min_tokens=0`, `presence_penalty=1.15`, `frequency_penalty=0.2` | API-based |
| `gpt-3.5-turbo` | OpenAI (`openai.chat.completions`) | `OPENAI_API_KEY` | `temperature=0.6`, `max_tokens=1024` (prompt sent as `role="system"`) | API-based |

### 3.5 Prompt Grounding & Error Handling Findings
- **Source citation**: Not instructed in any original prompt.
- **Strict context restriction**: Weakly phrased (*"based on the given context"*); no explicit prohibition against using parametric knowledge.
- **Insufficient context / hallucination handling**: Only *"If you are unsure about the answer, simply respond with, 'Sorry, I don't know.'"* No refusal parser or postprocessing.
- **Retry bug in original code**: In `lega_qa_new_model_trials.ipynb` Cells 25, 32, and 43, `for k in range(2):` omits `break` after a successful API call, causing every question to be queried twice and then deduplicated via `drop_duplicates(subset=['question'])`.

---

## 4. Benchmark Evaluation Methodology

- **Test Set 1 (50 questions)**: Columns `title`, `question`, `ground_truth`, `answer_generated`, `score`.
- **Test Set 2 (100 questions across 5 categories: Anticipatory Bail, Criminal Law, Cyber Crime, Juvenile Issues, Sex Crimes)**: Columns `question`, `answer`, `answer_generated`, `context` (RAG only), `type`.
- **Automated Metrics (`Codes/metric.ipynb`)**:
  - **Lexical**: ROUGE-1, ROUGE-2, ROUGE-L (F1, `use_stemmer=True`), NLTK `sentence_bleu([reference_tokens], text_tokens)`, NLTK `meteor_score([text_tokens], reference_tokens)` *(note: hypothesis and reference arguments are swapped relative to NLTK's signature `meteor_score(references, hypothesis)`)*.
  - **Semantic**: Cosine similarity of `sentence-transformers/all-mpnet-base-v2` embeddings.
  - **LLM-as-Judge (`Codes/Codes/auto_evaluation.ipynb`)**: LangChain `load_evaluator("qa", llm=ChatOpenAI(model="gpt-4"))` (requires `OPENAI_API_KEY`, paid API).
- **Manual Evaluation**: Legal experts rated answers on a 1–5 scale (`score` column); non-reproducible automatically.

---

## 5. Compatibility Analysis with Current Reproduction

| Component | Current Reproduction | Original Stage 2 (`lega_qa_new_model_trials.ipynb`) | Compatibility |
| :--- | :--- | :--- | :--- |
| Corpus & Embeddings | 7,221 docs, 130,085 chunks, `mxbai-embed-large-v1` (pinned `b33106f5...`), 1024-dim, no prefix/norm | `mxbai-embed-large-v1`, 1024-dim, no prefix/norm | **Directly compatible** |
| Vector Store | ChromaDB `ailqa_full_corpus_exp_d` (cosine) | ChromaDB | **Directly compatible** |
| Retrieval Outputs | Pre-computed `retrieval_cosine_test_set_2_top5.csv` & `retrieval_mmr_test_set_2_top5.csv` | Live `max_marginal_relevance_search` (top-2 used) | **Adapter needed**: consume pre-computed top-5 CSVs (configurable `context_k=2` for exact original parity or `context_k=5` for full top-5) |
| LLM Provider | Local CPU-only (16 GB RAM), no GPU | External APIs (HF, Replicate, OpenAI) | **Adapter needed**: pluggable provider interface with retry/backoff and rate-limit handling |

---

## 6. Identified Reproduction Gaps
1. `text-davinci-003` (Test Set 1 baseline) is permanently retired by OpenAI.
2. Original notebooks contain hardcoded empty paths (`path=''`) and empty API keys; no CLI, logging, or checkpoint/resume support.
3. Original Stage 2 RAG only passed **2** of the retrieved passages into `{context}`, despite retrieving 4; our retrieval evaluation uses top-5.
4. Original `meteor_score` call swaps hypothesis and reference arguments.
5. `gpt-4` LLM-as-judge and 70B/8x7B LLMs cannot run natively on a 16 GB RAM CPU-only Windows machine without external APIs or heavily quantized small local models (which would not preserve paper fidelity).

---

## 7. Proposed Modular Reproduction Architecture
Keep all new code under `reproduction/src/qa/`:
- `context_builder.py`: Deterministic context assembly from pre-computed `retrieval_cosine_test_set_2_top5.csv` and `retrieval_mmr_test_set_2_top5.csv` (supports `context_k=2` for original parity and `context_k=5` for full top-5; identical formatting for Cosine and MMR).
- `prompt_templates.py`: Versioned registry preserving the exact verbatim Stage 2 RAG prompt (`orig_stage2_rag`) and No-RAG prompt (`orig_stage2_norag`).
- `llm_client.py`: Provider-agnostic interface (`openai`, `huggingface`, `replicate`, or local `ollama`/GGUF fallback) with exponential-backoff retries, strict `break` on success, token/latency logging, and environment-variable-only secret loading.
- `run_qa_pipeline.py`: CLI runner executing identical `(model, prompt, temperature, max_tokens, seed)` across `cosine`, `mmr`, and optional `no_rag` arms, with per-question JSONL checkpointing so interrupted runs resume cleanly.
- `evaluate_qa_outputs.py`: Automated lexical (ROUGE-1/2/L, BLEU, METEOR with documented argument-order check) and semantic (`all-mpnet-base-v2`, CPU-feasible) evaluation, plus optional pluggable LLM-as-judge.

---

## 8. Staged Implementation Plan
1. **Stage A (Offline Scaffolding & Unit Tests)**: Implement `context_builder.py`, `prompt_templates.py`, `llm_client.py` (with mock provider), and `run_qa_pipeline.py` checkpointing; verify with unit tests (zero API calls).
2. **Stage B (Pilot 5-Question Dry Run)**: Run `cosine` vs. `mmr` on `ts2_q_001`–`ts2_q_005` using the chosen API provider (`gpt-3.5-turbo` / `Mixtral-8x7B` / `Llama3-70B`) to verify latency, cost, and output schema.
3. **Stage C (Full 100-Question Test Set 2 Run)**: Generate answers for all 100 questions under identical generation settings for `cosine` and `mmr` (and optional `no_rag` baseline).
4. **Stage D (Automated QA Evaluation)**: Compute ROUGE-1/2/L, BLEU, METEOR, and `all-mpnet-base-v2` semantic similarity locally on CPU, with category-wise breakdowns across all 5 legal categories.

---

## 9. Risks & Unresolved Questions
- **API access & cost**: Which LLM provider/key (`OPENAI_API_KEY`, `HF_TOKEN`, `REPLICATE_API_TOKEN`, or another provider) will be used for Stage B/C? Running 70B/8x7B models locally on 16 GB RAM CPU is not feasible; API inference is required for fidelity to the original paper.
- **Context window parity (`context_k=2` vs. `context_k=5`)**: Should we match the original notebook's `context_k=2` or use all `context_k=5` passages from our top-5 retrieval evaluation (or run both)?
- **Temperature (`0.6` vs. `0.0`)**: Original Stage 2 used `temperature=0.6` (stochastic); `temperature=0.0` improves reproducibility. Decide before Stage B.
- **METEOR bug**: Decide whether to compute standard NLTK `meteor_score([ref], hyp)` or report both standard and original-swapped scores for exact comparability.
