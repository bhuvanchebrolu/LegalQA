# AILQA — Automated QA Answer Evaluation Report (`qwen2.5:3b`)

> **Important Disclaimer**: These automated lexical and semantic metrics measure overlap with scraped Test Set 2 reference answers. **They do NOT establish legal correctness.** GPT-4 and human expert ratings are excluded.

## 1. Evaluation Scope & Denominators
- **Valid evaluated answers**: `100 / 100`
- **Excluded incomplete questions**: `[]` (`done_reason == 'length'`; retained in `evaluation_dataset.csv` with `eval_included = False`, never scored as `0.0`).
- **Semantic model**: `sentence-transformers/all-mpnet-base-v2` (revision: `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- **Elapsed time**: `104.919s`.

## 2. Overall Metrics (`n = 99`)
| Metric | Value (Mean ± Std) |
| :--- | ---: |
| **ROUGE-1 F1** | 0.1934 ± 0.1228 |
| **ROUGE-2 F1** | 0.0461 ± 0.0409 |
| **ROUGE-L F1** | 0.1131 ± 0.0559 |
| **Corpus BLEU (smoothed, primary)** | 0.0183 |
| Sentence BLEU (smoothed, secondary) | 0.0169 ± 0.0234 |
| **METEOR (corrected order)** | 0.2148 ± 0.0754 |
| **MPNet Cosine Similarity** | 0.6009 ± 0.1759 |

## 3. Category-Level Metrics
| Category | Valid n | ROUGE-1 | ROUGE-2 | ROUGE-L | Corpus BLEU | METEOR | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anticipatory_bail | 20/20 | 0.1971 | 0.0493 | 0.1215 | 0.0143 | 0.2213 | 0.6080 |
| Criminal | 20/20 | 0.1428 | 0.0313 | 0.0952 | 0.0085 | 0.2014 | 0.6364 |
| Cyber_crime | 20/20 | 0.1951 | 0.0448 | 0.1105 | 0.0202 | 0.2118 | 0.6213 |
| Juvenile | 20/20 | 0.1894 | 0.0464 | 0.1060 | 0.0208 | 0.1972 | 0.5597 |
| Sex_crime | 20/20 | 0.2425 | 0.0587 | 0.1324 | 0.0267 | 0.2419 | 0.5793 |
