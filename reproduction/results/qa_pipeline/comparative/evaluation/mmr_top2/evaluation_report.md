# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)

> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.

## 1. Evaluation Scope & Denominators
- **Valid evaluated answers**: `98 / 100`
- **Excluded incomplete questions**: `['ts2_q_012', 'ts2_q_066']` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).
- **Semantic model**: `sentence-transformers/all-mpnet-base-v2` (revision: `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- **Elapsed time**: `238.337s`.

## 2. Overall Metrics (`n = 99`)
| Metric | Value (Mean ± Std) |
| :--- | ---: |
| **ROUGE-1 F1** | 0.1882 ± 0.1226 |
| **ROUGE-2 F1** | 0.0462 ± 0.0432 |
| **ROUGE-L F1** | 0.1122 ± 0.0555 |
| **Corpus BLEU (smoothed, primary)** | 0.0193 |
| Sentence BLEU (smoothed, secondary) | 0.0171 ± 0.0251 |
| **METEOR (corrected order)** | 0.2120 ± 0.0736 |
| **MPNet Cosine Similarity** | 0.6072 ± 0.1665 |

## 3. Category-Level Metrics
| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anticipatory_bail | 19/20 | 0.1743 | 0.0456 | 0.1142 | 0.0156 | 0.2131 | 0.5894 |
| Criminal | 20/20 | 0.1400 | 0.0311 | 0.0948 | 0.0078 | 0.2003 | 0.6334 |
| Cyber_crime | 19/20 | 0.2164 | 0.0527 | 0.1218 | 0.0251 | 0.2214 | 0.6024 |
| Juvenile | 20/20 | 0.1826 | 0.0497 | 0.1025 | 0.0230 | 0.1946 | 0.5967 |
| Sex_crime | 20/20 | 0.2285 | 0.0524 | 0.1284 | 0.0240 | 0.2313 | 0.6130 |
