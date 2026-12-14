# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)

> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.

## 1. Evaluation Scope & Denominators
- **Valid evaluated answers**: `100 / 100`
- **Excluded incomplete questions**: `[]` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).
- **Semantic model**: `sentence-transformers/all-mpnet-base-v2` (revision: `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- **Elapsed time**: `247.447s`.

## 2. Overall Metrics (`n = 99`)
| Metric | Value (Mean ± Std) |
| :--- | ---: |
| **ROUGE-1 F1** | 0.1977 ± 0.1271 |
| **ROUGE-2 F1** | 0.0475 ± 0.0436 |
| **ROUGE-L F1** | 0.1141 ± 0.0580 |
| **Corpus BLEU (smoothed, primary)** | 0.0195 |
| Sentence BLEU (smoothed, secondary) | 0.0175 ± 0.0246 |
| **METEOR (corrected order)** | 0.2169 ± 0.0755 |
| **MPNet Cosine Similarity** | 0.5991 ± 0.1803 |

## 3. Category-Level Metrics
| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anticipatory_bail | 20/20 | 0.1958 | 0.0441 | 0.1178 | 0.0132 | 0.2182 | 0.5880 |
| Criminal | 20/20 | 0.1444 | 0.0330 | 0.0969 | 0.0079 | 0.1994 | 0.6423 |
| Cyber_crime | 20/20 | 0.2078 | 0.0489 | 0.1121 | 0.0262 | 0.2225 | 0.6028 |
| Juvenile | 20/20 | 0.1805 | 0.0509 | 0.1045 | 0.0217 | 0.1985 | 0.5757 |
| Sex_crime | 20/20 | 0.2598 | 0.0605 | 0.1393 | 0.0281 | 0.2462 | 0.5865 |
