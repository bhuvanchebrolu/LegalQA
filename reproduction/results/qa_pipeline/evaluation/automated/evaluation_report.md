# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)

> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.

## 1. Evaluation Scope & Denominators
- **Valid evaluated answers**: `99 / 100`
- **Excluded incomplete questions**: `['ts2_q_066']` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).
- **Semantic model**: `sentence-transformers/all-mpnet-base-v2` (revision: `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- **Elapsed time**: `126.596s`.

## 2. Overall Metrics (`n = 99`)
| Metric | Value (Mean ± Std) |
| :--- | ---: |
| **ROUGE-1 F1** | 0.1887 ± 0.1233 |
| **ROUGE-2 F1** | 0.0462 ± 0.0438 |
| **ROUGE-L F1** | 0.1118 ± 0.0551 |
| **Corpus BLEU (smoothed, primary)** | 0.0192 |
| Sentence BLEU (smoothed, secondary) | 0.0170 ± 0.0250 |
| **METEOR (corrected order)** | 0.2135 ± 0.0732 |
| **MPNet Cosine Similarity** | 0.6114 ± 0.1636 |

## 3. Category-Level Metrics
| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anticipatory_bail | 20/20 | 0.1795 | 0.0456 | 0.1145 | 0.0156 | 0.2174 | 0.5972 |
| Criminal | 20/20 | 0.1398 | 0.0300 | 0.0941 | 0.0076 | 0.2018 | 0.6376 |
| Cyber_crime | 19/20 | 0.2146 | 0.0537 | 0.1201 | 0.0254 | 0.2229 | 0.6125 |
| Juvenile | 20/20 | 0.1826 | 0.0497 | 0.1025 | 0.0230 | 0.1946 | 0.5967 |
| Sex_crime | 20/20 | 0.2285 | 0.0524 | 0.1284 | 0.0240 | 0.2313 | 0.6130 |
