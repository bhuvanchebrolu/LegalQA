# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)

> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.

## 1. Evaluation Scope & Denominators
- **Valid evaluated answers**: `96 / 100`
- **Excluded incomplete questions**: `['ts2_q_003', 'ts2_q_034', 'ts2_q_049', 'ts2_q_066']` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).
- **Semantic model**: `sentence-transformers/all-mpnet-base-v2` (revision: `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- **Elapsed time**: `140.296s`.

## 2. Overall Metrics (`n = 99`)
| Metric | Value (Mean ± Std) |
| :--- | ---: |
| **ROUGE-1 F1** | 0.1939 ± 0.1249 |
| **ROUGE-2 F1** | 0.0469 ± 0.0448 |
| **ROUGE-L F1** | 0.1111 ± 0.0551 |
| **Corpus BLEU (smoothed, primary)** | 0.0204 |
| Sentence BLEU (smoothed, secondary) | 0.0182 ± 0.0274 |
| **METEOR (corrected order)** | 0.2084 ± 0.0749 |
| **MPNet Cosine Similarity** | 0.6081 ± 0.1649 |

## 3. Category-Level Metrics
| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anticipatory_bail | 19/20 | 0.1855 | 0.0465 | 0.1137 | 0.0155 | 0.2049 | 0.5946 |
| Criminal | 20/20 | 0.1403 | 0.0295 | 0.0906 | 0.0062 | 0.1843 | 0.6203 |
| Cyber_crime | 19/20 | 0.2124 | 0.0542 | 0.1140 | 0.0298 | 0.2185 | 0.6518 |
| Juvenile | 19/20 | 0.1856 | 0.0491 | 0.1038 | 0.0238 | 0.1977 | 0.5697 |
| Sex_crime | 19/20 | 0.2487 | 0.0560 | 0.1342 | 0.0279 | 0.2381 | 0.6037 |
