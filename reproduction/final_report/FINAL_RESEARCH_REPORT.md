# An AILQA-Inspired Local Retrieval-Augmented Generation Pipeline for Indian Legal Question Answering: Implementation, Comparative Evaluation, and Independent Audit

---

## 1. Abstract
Indian legal question answering (QA) requires synthesizing long, domain-specific statutes, Supreme Court judgments, and legal articles while minimizing unsupported claims. Guided methodologically by the AILQA framework (Nigam et al., 2026), we implement and evaluate a reproducible, CPU-only local Retrieval-Augmented Generation (RAG) pipeline over the 7,221-document AILQA legal corpus (`130,085` chunks indexed in ChromaDB using `mixedbread-ai/mxbai-embed-large-v1`, 1024-dim float32, cosine distance). We evaluate retrieval diversity across Cosine Similarity and Maximal Marginal Relevance (MMR) on Test Set 2 (100 questions across five criminal-law categories), execute a frozen baseline QA generation run (`qwen2.5:3b` via Ollama, MMR top-2, original Stage 2 RAG prompt v1.0, `n = 99/100` valid), and conduct a controlled 2 × 2 comparative experiment varying retrieval strategy (`cosine` vs. `mmr`) and context size (`top_k = 2` vs. `top_k = 5`, 400 total generations). Across all four comparative configurations, valid completion counts were `100/100` (`cosine_top2`), `100/100` (`cosine_top5`), `98/100` (`mmr_top2`), and `96/100` (`mmr_top5`), with MPNet semantic similarity ranging from `0.5991` to `0.6081`, ROUGE-1 F1 from `0.1882` to `0.1977`, corrected METEOR from `0.2084` to `0.2169`, and smoothed Corpus BLEU from `0.0183` to `0.0204`. Paired statistical tests across all 28 metric × contrast pairs (paired bootstrap 95% CIs, Wilcoxon signed-rank, paired t-tests, and Holm-Bonferroni correction) found **no statistically significant differences** (`min p_holm = 0.2129`). An independent read-only audit validated all 28 metric checks, provenance counts, and baseline SHA-256 hashes (**`VALIDATED WITH CAVEATS`**). Automated text metrics do not establish legal correctness; human legal expert evaluation remains essential.

---

## 2. Introduction
Legal information in India is distributed across lengthy Supreme Court judgments, statutory enactments, and legal commentary. Standalone Large Language Models (LLMs) relying solely on parametric memory risk hallucinating statutory sections, misstating procedural rules, or failing to reflect jurisdiction-specific Indian law. Retrieval-Augmented Generation (RAG) addresses this by grounding answer generation in passages retrieved from a curated legal corpus. However, RAG effectiveness depends critically on chunking, embedding fidelity, retrieval strategy, context window budget, and rigorous evaluation. This project builds a fully reproducible, locally executable Indian legal QA RAG pipeline on consumer CPU-only hardware (Windows, 16 GB RAM) and systematically studies how retrieval strategy and context size influence downstream generation.

---

## 3. Related Work and Reference Methodology
This work uses **AILQA: Evaluating AI-Driven Legal Question Answering Systems for the Indian Legal System** (Nigam et al., `arXiv:2607.18825`, repository `D:\legalQA\AILQA`) as its methodological reference.
- **Original paper & repository (`Codes/legal_question_answering.ipynb`, `Codes/Codes/lega_qa_new_model_trials.ipynb`)**: Evaluated API-based LLMs (`text-davinci-003` [retired], `Mixtral-8x7B`, `Llama3-70B`, `GPT-3.5-Turbo`) with `text-embedding-ada-002`, `instructor-large`, and `mixedbread-ai/mxbai-embed-large-v1`, using `temperature=0.6`, top-2 MMR concatenation, ROUGE/BLEU/METEOR/MPNet, GPT-4 LLM-as-judge, and human 1–5 legal expert ratings.
- **Adaptations in this project**: (1) All new work is isolated under `reproduction/`; (2) Full-corpus chunking uses sentence-aware `RecursiveCharacterTextSplitter` (1500/150) rather than fixed `CharacterTextSplitter`; (3) Corpus embeddings were generated via a checksummed GPU-to-CPU handoff pipeline (`reproduction/gpu_handoff/`) and imported into CPU ChromaDB; (4) Generation uses local `qwen2.5:3b` via Ollama (`temperature=0.0`, `max_output_tokens=1024`) with atomic v2.0 per-question checkpointing; (5) Evaluation corrects the swapped-argument METEOR bug found in `Codes/metric.ipynb` and excludes paid GPT-4 and fabricated human scores. **Exact reproduction of the paper's API-based LLM results is not claimed.**

---

## 4. Dataset and Legal Corpus
- **Legal Corpus (`Dataset_For_Context/`)**: `7,221` UTF-8 single-line TXT files (`168.46 MB`) comprising `6,942` Supreme Court Judgments, `264` Legal Articles, and `15` Acts. Corpus audit (`reproduction/src/corpus_audit.py`) identified `7,183` unique SHA-256 hashes and `38` exact duplicate files; all `7,221` source documents were preserved without silent dropping.
- **Benchmark Dataset (`Test Set 2/test_questions_100.csv`)**: `100` unique Indian legal QA pairs evenly distributed across five categories (`20` each): `Anticipatory_bail`, `Criminal`, `Cyber_crime`, `Juvenile`, and `Sex_crime`. All `100` reference answers are non-empty (`100/100` exact `question_id` and `question`-text alignment verified).
- **Dataset Limitations**: Test Set 2 reference answers are scraped informal legal Q&A responses (median `50` words, mean `87.3` words) that occasionally contain legal inaccuracies (e.g., `ts2_q_001`). They serve as benchmark alignment references, not unquestionable legal truth.

---

## 5. System Architecture
```mermaid
flowchart TD
    A["Legal Corpus (7,221 TXT Docs)"] --> B["RecursiveCharacterTextSplitter (1500 / 150)"]
    B --> C["130,085 Chunks + Deterministic IDs"]
    C --> D["GPU Handoff Embedding (mxbai-embed-large-v1, 1024-dim float32)"]
    D --> E["CPU ChromaDB Import (ailqa_full_corpus_exp_d, cosine)"]
    Q["Test Set 2 Question (100 Qs)"] --> QE["Pinned Mxbai CPU Query Encoder + NPZ Cache"]
    QE --> R{"Retrieval Strategy"}
    E --> R
    R -->|Cosine| C1["Top-k Cosine (k=2 or k=5)"]
    R -->|MMR| M1["Client-side MMR (fetch_k=20, lambda=0.5, k=2 or k=5)"]
    C1 --> CTX["QAContextBuilder: Join Passages with '\\n' (Provenance Kept Separate)"]
    M1 --> CTX
    CTX --> P["Prompt: original_stage2_rag v1.0"]
    P --> LLM["Local Ollama (qwen2.5:3b, temp=0.0, max_tokens=1024)"]
    LLM --> CK["Atomic v2.0 Per-Question Checkpoints + CSV/JSON Exports"]
    CK --> EV["Automated Evaluation (ROUGE, Corpus/Sent BLEU, Corrected METEOR, MPNet)"]
    EV --> ST["Paired Statistical Analysis (Bootstrap CIs, Wilcoxon, Paired t, Holm)"]
```

---

## 6. Implementation Details
- **Environment**: Windows, Python `3.11.9` (`reproduction/venv`), CPU-only, 16 GB RAM, PyTorch `2.15.0+cpu`, ChromaDB `1.5.9`, `sentence-transformers 6.3.0`, `nltk 3.10.4`, `rouge-score 0.1.2`, `scipy 1.17.1`, `scikit-learn 1.9.1`.
- **Embeddings & Index**: `mixedbread-ai/mxbai-embed-large-v1` (pinned revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`, 1024-dim float32, no prefixes, no normalization), ChromaDB collection `ailqa_full_corpus_exp_d` (`130,085` chunks, cosine distance).
- **Local LLM**: Ollama `0.40.21` (`http://localhost:11434/api/chat`), `qwen2.5:3b` (digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, `1.9 GB`, stored on `D:\OllamaModels`). *(Note: `qwen3:4b` was evaluated in a 5-question smoke test and `/no_think` diagnostic and ruled non-viable on CPU due to unavoidable thinking-token exhaustion and timeouts under Ollama 0.40.21's template.)*
- **Prompt**: `original_stage2_rag` v1.0 (`reproduction/src/qa_prompts.py`), byte-for-byte verbatim from `Codes/Codes/lega_qa_new_model_trials.ipynb` Cell 12 (`prompt_content_hash`: `de1c927ea4772d7c2e7856894bd47d0e0cef0711768627382ed8772d4da3698e`).
- **Generation & Checkpointing**: `temperature = 0.0`, `max_output_tokens = 1024`, `timeout = 180s`, `retries = 0`. `reproduction/src/qa_generation.py` enforces v2.0 configuration fingerprinting (`model_digest`, `prompt_content_hash`, `dataset_content_hash`, `retrieval_index_identity`, `embedding_model_revision`, `provider`), atomic JSON checkpointing (`os.replace`), strict `done_reason == "stop"` validation, and separate provenance CSVs.

---

## 7. Retrieval Experiments
Annotation-independent evaluation (`reproduction/src/automated_retrieval_evaluation.py`, `reproduction/results/full_corpus_evaluation/automated_results/AUTOMATED_EVALUATION_REPORT.md`) compared Cosine vs. MMR top-5 across all 100 Test Set 2 questions (`603/603` retrieved chunk embeddings fetched read-only from ChromaDB):
- **Intra-list diversity (ILD)**: MMR `0.2934` vs. Cosine `0.2350` (`+0.0583`, 95% CI `[+0.0524, +0.0641]`, `p < 0.000001`).
- **Unique source documents per question**: MMR `4.86` vs. Cosine `4.46` (`+0.40`, 95% CI `[+0.25, +0.56]`, `p = 0.000005`).
- **Within-question exact-text duplicates**: MMR `0 / 500` (`0.0%`) vs. Cosine `14 / 500` (`2.8%`, `p = 0.000183`).
- **Mean query-to-passage cosine distance**: Cosine `0.2956` vs. MMR `0.3056` (`+0.0100`, `p < 0.000001`).
- **Blinded Human Annotation Pool**: Prepared (`768` unique candidates, `1,000` provenance rows) under `reproduction/results/full_corpus_evaluation/full_annotation/`; human annotation is deferred. **Retrieval diversity does not establish legal relevance.**

---

## 8. QA Generation Experiments
- **Frozen Baseline (`reproduction/results/qa_pipeline/generation/qwen2_5_3b_full_test_set_2/`)**: `qwen2.5:3b`, MMR top-2, `original_stage2_rag` v1.0, `temperature = 0.0`, `max_output_tokens = 1024`. Completed `99 / 100` valid answers (`ts2_q_066` truncated at `1,024` tokens, `done_reason == "length"`), total wall-clock `7,087.907s` (`1h 58m 08s`), mean latency `68.368s`, `78,855` prompt tokens, `41,136` output tokens. Frozen via SHA-256 hashes in `reproduction/comparative_experiments/baseline_integrity_hashes.json`.
- **Comparative Runs (`reproduction/results/qa_pipeline/comparative/`)**: Executed independently in four isolated directories (`cosine_top2`, `cosine_top5`, `mmr_top2`, `mmr_top5`) with distinct v2.0 fingerprints and fresh checkpoints, never sharing baseline checkpoints or merging denominators.

---

## 9. Automated Answer Evaluation (Frozen Baseline)
Evaluated via `reproduction/src/evaluate_qa_answers.py` (`reproduction/results/qa_pipeline/evaluation/automated/evaluation_report.md`) and independently validated in `reproduction/evaluation_audit/INDEPENDENT_METRIC_VALIDATION.md` (`max diff <= 5e-07`):
- **Valid denominator**: `n = 99 / 100` (`ts2_q_066` excluded with `NaN` metrics; category counts `20, 20, 19, 20, 20`).
- **Baseline Overall Results (`n = 99`)**: ROUGE-1 F1 `0.1887 ± 0.1233`, ROUGE-2 F1 `0.0462 ± 0.0438`, ROUGE-L F1 `0.1118 ± 0.0551`, Corpus BLEU (smoothed `method1`) `0.0192`, Sentence BLEU `0.0170 ± 0.0250`, Corrected METEOR `0.2135 ± 0.0732`, MPNet Cosine Similarity (`all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`) `0.6114 ± 0.1636`.
- **Length Asymmetry**: Generated answers average `334.3` words (median `325.0`) vs. `87.3` words (median `50.0`) for reference answers (**3.83× mean ratio, 5.73× median ratio**; `7.52×` in `Criminal`), explaining low precision-sensitive n-gram overlap (BLEU/ROUGE) despite moderate MPNet semantic similarity.

---

## 10. Comparative Experiments (2 × 2 Matrix)
From `reproduction/comparative_experiments/COMPARATIVE_RESULTS.csv`, `CATEGORY_COMPARISON.csv`, and `PAIRED_STATISTICAL_TESTS.csv`:

| Config | Retrieval & `k` | Valid `n` | Excluded | Mean Words | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Corpus BLEU | Sent. BLEU | METEOR | MPNet Sim |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** `cosine_top2` | Cosine, `k=2` | 100 | 0 | 332.6 | `0.1977` | `0.0475` | `0.1141` | `0.0195` | `0.0175` | `0.2169` | `0.5991` |
| **E2** `cosine_top5` | Cosine, `k=5` | 100 | 0 | 334.3 | `0.1934` | `0.0461` | `0.1131` | `0.0183` | `0.0169` | `0.2148` | `0.6009` |
| **E3** `mmr_top2` | MMR, `k=2` | 98 | 2 | 331.1 | `0.1882` | `0.0462` | `0.1122` | `0.0193` | `0.0171` | `0.2120` | `0.6072` |
| **E4** `mmr_top5` | MMR, `k=5` | 96 | 4 | 332.3 | `0.1939` | `0.0469` | `0.1111` | `0.0204` | `0.0182` | `0.2084` | `0.6081` |

- **Statistical Comparisons (`28` paired tests = `7` metrics × `4` primary contrasts)**: Per-question metrics used 10,000 paired bootstrap resamples, Wilcoxon signed-rank, paired t-tests, and Holm-Bonferroni correction; Corpus BLEU used 2,000 paired bootstrap resamples recomputing `corpus_bleu` per resample.
- **Finding**: **Zero statistically significant differences across all 28 tests (`min p_holm = 0.2129`)**. Largest descriptive gap was `cosine_top2` vs. `mmr_top2` on ROUGE-1 (`-0.0090`, 95% CI `[-0.0174, -0.0009]`, `p_raw = 0.0532`, `p_holm = 0.2129`).

---

## 11. Failure Analysis
From `reproduction/comparative_experiments/audit/FAILURE_ANALYSIS.csv`, `6 / 400` (`1.5%`) generations were incomplete—all under MMR:
- **`mmr_top2` (2)**: `ts2_q_012` (`Anticipatory_bail`, CPU timeout `>180s`), `ts2_q_066` (`Cyber_crime`, `done_reason=length`, `1,024` output tokens, `792` prompt tokens).
- **`mmr_top5` (4)**: `ts2_q_003` (`Anticipatory_bail`, timeout `>180s`), `ts2_q_034` (`Juvenile`, `done_reason=length`, `1,024` output tokens, `1,997` prompt tokens), `ts2_q_049` (`Sex_crime`, timeout `>180s`), `ts2_q_066` (`Cyber_crime`, `done_reason=length`, `1,024` output tokens, `1,851` prompt tokens).
- `ts2_q_066` consistently hit the `1,024`-token ceiling across baseline, `mmr_top2`, and `mmr_top5`. Incomplete answers were excluded (`NaN`) rather than scored as `0.0` to avoid conflating runtime/token limits with zero answer quality.

---

## 12. Discussion
- **Measured findings**: (1) MMR significantly increases retrieval diversity and eliminates exact-text duplicates in top-5 retrieval; (2) Under `qwen2.5:3b` and `original_stage2_rag` v1.0, neither Cosine vs. MMR nor `top_k=2` vs. `top_k=5` produced statistically significant differences on automated lexical or semantic metrics; (3) `top_k=5` increases prompt tokens ~2.4× and runtime ~20–30% without measurable automated-metric gain.
- **Hypotheses / Interpretation**: With a 3B local model and a concise prompt that does not enforce structured citation, additional context passages (`k=5`) may dilute focus rather than improve surface overlap with short reference answers. Operational reliability favors `top_k=2` on CPU-only hardware.

---

## 13. Limitations
1. **No human legal expert evaluation** and **no verified legal correctness scores**.
2. **No human-judgment retrieval relevance metrics** (Precision@5, Recall@5, MRR, nDCG@5 remain pending human annotation of the 768-candidate pool).
3. **Automated text/embedding metrics do not establish factual accuracy or evidence grounding.**
4. **Answer/reference length asymmetry** (~3.8×) depresses BLEU and ROUGE F1.
5. **CPU-only inference constraints** (`180s` timeout, `1,024`-token ceiling) led to `6 / 400` incomplete MMR generations.
6. **Local-model adaptation** (`qwen2.5:3b`) rather than exact reproduction of the original paper's 70B/8x7B/GPT-3.5 API models.
7. **Statistical non-significance does not establish equivalence** between configurations.

---

## 14. Conclusion and Future Work
We delivered a fully audited, checkpointed, reproducible local Indian legal QA RAG pipeline over 130,085 indexed legal chunks and executed a controlled 2 × 2 comparative study (`VALIDATED WITH CAVEATS`). On automated metrics, neither retrieval strategy nor context size (`k=2` vs. `k=5`) showed a statistically significant advantage under `qwen2.5:3b`. Future work (not yet implemented) includes completing the blinded 768-candidate human retrieval annotation, conducting legal expert evaluation of answer correctness and evidence grounding, testing the prepared `evidence_grounded` citation-aware prompt, and evaluating stronger local or API LLMs.
