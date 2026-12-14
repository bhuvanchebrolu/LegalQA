# AILQA Local RAG Pipeline — Project Completion Summary

## 1. Completed Components
- **Corpus Audit & Full-Corpus Indexing**: Audited `7,221` legal documents (`38` exact duplicates preserved), chunked into `130,085` chunks (`RecursiveCharacterTextSplitter`, 1500/150), embedded via checksummed GPU-to-CPU handoff (`mixedbread-ai/mxbai-embed-large-v1`, 1024-dim float32), and verified in CPU ChromaDB (`ailqa_full_corpus_exp_d`).
- **Retrieval & Diversity Evaluation**: Implemented `full_corpus_retrieval.py` (Cosine & MMR, cached query embeddings), `automated_retrieval_evaluation.py` (diversity, overlap, paired bootstrap CIs), and the blinded 768-candidate human annotation workflow (`full_annotation/`).
- **Modular Local QA Pipeline**: Implemented `qa_context_builder.py`, `qa_prompts.py` (exact verbatim `original_stage2_rag` v1.0 + experimental `evidence_grounded`), `llm_provider.py` (local Ollama), and `qa_generation.py` (atomic `v2.0` per-question checkpointing & resume).
- **Frozen Baseline & Automated Evaluation**: Completed `qwen2.5:3b` MMR top-2 baseline (`99/100` valid), implemented `evaluate_qa_answers.py` (ROUGE-1/2/L, Corpus/Sentence BLEU, corrected METEOR, MPNet), and independently validated all metrics (`INDEPENDENT_METRIC_VALIDATION.md`).
- **Controlled 2 × 2 Comparative Study & Final Audit**: Executed 400 generations across `cosine_top2`, `cosine_top5`, `mmr_top2`, and `mmr_top5`, ran 28 paired statistical tests with Holm-Bonferroni correction, and passed the independent read-only audit (`VALIDATED WITH CAVEATS`).

---

## 2. Key Implementation Decisions
- **Local `qwen2.5:3b` over `qwen3:4b`**: Empirical smoke testing and `/no_think` diagnostics showed `qwen3:4b`'s Ollama 0.40.21 template unconditionally forced thinking tokens, causing 40–50% empty answers and 180s timeouts on CPU. `qwen2.5:3b` achieved `96–100%` natural completion (`done_reason == "stop"`).
- **Corrected METEOR Ordering**: Fixed the swapped `(hypothesis, reference)` bug identified in `Codes/metric.ipynb`.
- **Strict Exclusion of Incomplete Answers**: Incomplete generations (`done_reason == "length"` or timeout) are retained for auditability (`eval_included = False`) and excluded from metric denominators rather than artificially scored as `0.0`.

---

## 3. Verified Experimental Results
- **Frozen Baseline (`mmr`, `top_k=2`, `n=99`)**: ROUGE-1 `0.1887`, ROUGE-2 `0.0462`, ROUGE-L `0.1118`, Corpus BLEU `0.0192`, METEOR `0.2135`, MPNet `0.6114`.
- **Comparative 2 × 2 (`E1`–`E4`)**: Valid counts `100, 100, 98, 96`; ROUGE-1 `0.1882–0.1977`; Corpus BLEU `0.0183–0.0204`; METEOR `0.2084–0.2169`; MPNet `0.5991–0.6081`. **Zero statistically significant differences across all 28 paired tests after Holm correction (`min p_holm = 0.2129`).**
- **Integrity**: All `8/8` baseline SHA-256 hashes unchanged; ChromaDB `130,085` chunks unchanged; original repository files untouched.

---

## 4. What Is and Is Not Claimed
- **Claimed**: A reproducible, independently audited, CPU-executable local Indian legal RAG pipeline with validated automated text/embedding metrics and controlled comparative statistical analysis.
- **Not Claimed**: Exact reproduction of the original paper's API-based LLM results; legal accuracy or factual correctness of generated answers; human-judged retrieval relevance (Precision@5/Recall@5/MRR/nDCG@5); or statistical equivalence between configurations.
