# AILQA Full-Corpus Annotation-Independent Retrieval Evaluation

## 1. Dataset & Retrieval Configuration
- **Corpus**: 7,221 legal documents (`Dataset_For_Context/`), 130,085 indexed chunks (`exp_d_recursive_1500_150`).
- **Benchmark**: Test Set 2 (100 legal questions), top-5 passages per question.
- **Embedding Model**: `mixedbread-ai/mxbai-embed-large-v1` (1024-dim float32, cosine distance).
- **ChromaDB Collection**: `ailqa_full_corpus_exp_d` (read-only embedding lookup: `603/603` retrieved chunks fetched).
- **Reproducibility**: Fixed random seed `42` (10,000 paired bootstrap resamples).

## 2. Metric Definitions & Formulas
- **Total unique retrieved chunks / source documents**: Distinct `chunk_id`s and `source_filename`s across all 500 retrieved slots.
- **Average unique source documents per question**: Mean count of distinct `source_filename`s in each question's top-5.
- **Average pairwise Jaccard across questions**: Mean $|A_i \cap A_j| / |A_i \cup A_j|$ over all $\binom{100}{2} = 4,950$ question pairs.
- **Mean pairwise embedding cosine similarity**: Mean cosine similarity over all $\binom{5}{2} = 10$ passage-embedding pairs within each question's top-5, averaged across 100 questions.
- **Intra-list diversity (ILD)**: $1 - \text{mean pairwise embedding cosine similarity}$.
- **Within-question exact duplicate rate**: Fraction of 500 slots duplicating an identical passage text (`candidate_id`) already retrieved for the same question.
- **Source-document concentration**: Gini coefficient, Herfindahl-Hirschman Index ($\text{HHI} = \sum p_d^2$), and normalized Shannon entropy ($H / \log_2 N$).

## 3. Results: Cosine vs. MMR
| Metric | Cosine | MMR |
| :--- | ---: | ---: |
| Total unique `chunk_id`s (out of 500) | 392 | 406 |
| Total unique exact passages | 486 | 500 |
| Total unique source documents | 288 | 307 |
| Avg unique source docs / question (std) | 4.46 (0.8217) | 4.86 (0.4025) |
| Avg pairwise Jaccard across questions | 0.00486 | 0.004149 |
| Mean pairwise embedding cosine similarity | 0.765 | 0.7066 |
| Intra-list diversity (1 − mean cos sim) | 0.235 | 0.2934 |
| Within-question exact duplicates (rate) | 14 (0.028) | 0 (0.0) |
| Within-question same-doc redundancy rate | 0.108 | 0.028 |
| Source-doc Gini / HHI / Norm. Entropy | 0.3562 / 0.007376 / 0.9439 | 0.3276 / 0.006504 / 0.9507 |
| Mean query-to-passage cosine distance | 0.2956 | 0.3056 |
| Retrieval latency / question | Unavailable (not recorded) | Unavailable (not recorded) |

## 4. Cosine vs. MMR Overlap
- **Corpus-level chunk overlap**: `195` shared chunks (`Jaccard = 0.3234`); Cosine-only = `197`, MMR-only = `211`.
- **Per-question chunk overlap**: mean `2.16 / 5` (`Jaccard = 0.2907 ± 0.1469`).
- **Per-question source-document overlap**: mean `2.35` (`Jaccard = 0.3558`).
- **Per-question slot swaps**: MMR introduced `284` unique chunk slots across the 100 questions (replaced `284` Cosine-only slots).

## 5. Paired Statistical Comparisons (MMR − Cosine, n = 100)
| Metric | Cosine Mean | MMR Mean | Diff (MMR − Cos) | 95% Bootstrap CI | Wilcoxon p | Paired t p |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| unique_source_docs_per_question | 4.46 | 4.86 | 0.4 | [0.25, 0.56] | 5e-06 | 1e-06 |
| exact_text_duplicates_per_question | 0.14 | 0.0 | -0.14 | [-0.21, -0.08] | 0.000183 | 0.000116 |
| mean_query_cosine_distance | 0.2956 | 0.3056 | 0.01 | [0.0091, 0.011] | 0.0 | 0.0 |
| mean_pairwise_embedding_cosine_similarity | 0.765 | 0.7066 | -0.0583 | [-0.0641, -0.0524] | 0.0 | 0.0 |
| intra_list_diversity | 0.235 | 0.2934 | 0.0583 | [0.0524, 0.0641] | 0.0 | 0.0 |

## 6. Interpretation & Limitations
- MMR materially increases intra-list embedding diversity, eliminates within-question exact-text duplicates, and increases unique source documents per question, at the expected cost of slightly higher mean query-to-passage cosine distance.
- **Strict limitation**: Diversity and overlap differences are **not** evidence of superior legal relevance or answer quality. Precision@5, Pooled Recall@5, MRR, nDCG@5, Hit Rate@5, and evidence-support rates require completed independent human annotations.
- **Unavailable measurements**: Per-question retrieval latency was not recorded in the original retrieval CSVs and is intentionally omitted.
