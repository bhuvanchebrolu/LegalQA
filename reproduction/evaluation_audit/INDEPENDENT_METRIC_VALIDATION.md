# AILQA — Independent Validation of Automated Answer-Quality Metrics

> **Scope**: Independent read-only audit of `reproduction/src/evaluate_qa_answers.py` and its outputs under `reproduction/results/qa_pipeline/evaluation/automated/`. No generated answers, reference answers, metric outputs, datasets, or ChromaDB collections were modified.

---

## 1. Implementation Audit
Reviewed `reproduction/src/evaluate_qa_answers.py` and `reproduction/tests/test_evaluate_qa_answers.py`:
- **ROUGE**: Uses `rouge_score.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)` with `scorer.score(target=reference_answer, prediction=generated_answer)` and extracts `.fmeasure` (F1). Correct ordering and F1 extraction.
- **BLEU**: Uses `nltk.translate.bleu_score.corpus_bleu` with `SmoothingFunction().method1` and consistent lowercase `word_tokenize` over all 99 valid `(reference, hypothesis)` pairs (primary) and per category. `sentence_bleu_smoothed` is computed separately per question and is not confused with corpus BLEU (`0.019231` vs. `0.016991`).
- **METEOR**: Uses `nltk.translate.meteor_score.meteor_score([ref_toks], hyp_toks)` with NLTK `wordnet` loaded from `reproduction/nltk_data/`. Correctly fixes the swapped-argument bug in `Codes/metric.ipynb`.
- **MPNet Semantic Similarity**: Uses `sentence-transformers/all-mpnet-base-v2` (local snapshot revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`) to encode both generated and reference answers with the same encoder, computing row-wise cosine similarity for each aligned `(generated, reference)` pair.

---

## 2. Independent Numerical Validation
Independently recomputed overall means/stds, category means/stds, and corpus BLEU directly from `per_question_metrics.csv` and `evaluation_dataset.csv`:
- **Overall aggregation max absolute diff** (across all 6 per-question metrics, mean & std): **`4.5e-07`** (exact match within 6-decimal rounding).
- **Corpus BLEU max absolute diff**: **`4.4e-07`** (exact match; confirmed distinct from mean sentence BLEU).
- **Category aggregation max absolute diff**: **`5.0e-07`** (exact match across all 5 categories × 6 metrics).

---

## 3. Overall & Category Aggregation Verification
- **Overall denominator**: **`99`** (`valid_n = 99`, `total_n = 100`, `excluded_n = 1`).
- **Category denominators**: `Anticipatory_bail: 20`, `Criminal: 20`, `Cyber_crime: 19`, `Juvenile: 20`, `Sex_crime: 20`.
- **Excluded question (`ts2_q_066`)**: `eval_included == False`, and all 6 metric columns are `NaN` (`q66_all_nan: True`). No missing values were coerced to `0.0`.

---

## 4. Answer / Reference Length Analysis (`n = 99` Valid Answers)
| Statistic | Generated Answer (Words) | Reference Answer (Words) | Ratio (Gen / Ref) |
| :--- | ---: | ---: | ---: |
| **Mean** | 334.3 | 87.3 | **3.83×** |
| **Median** | 325.0 | 50.0 | **5.73×** (median per-Q ratio) |
| **Minimum** | 110 | 3 | — |
| **Maximum** | 611 | 985 | — |

| Category (`n`) | Mean Generated Words | Mean Reference Words | Mean Ratio | ROUGE-1 | Corpus BLEU | MPNet Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Anticipatory_bail` (20) | 336.0 | 70.6 | 4.76× | 0.1795 | 0.0156 | 0.5972 |
| `Criminal` (20) | 341.2 | 45.4 | **7.52×** | 0.1398 | 0.0076 | **0.6376** |
| `Cyber_crime` (19) | 303.1 | 133.2 | 2.28× | 0.2146 | 0.0254 | 0.6125 |
| `Juvenile` (20) | 372.6 | 84.8 | 4.39× | 0.1826 | 0.0230 | 0.5967 |
| `Sex_crime` (20) | 317.1 | 104.8 | 3.03× | 0.2285 | 0.0240 | 0.6130 |

**Interpretation**: Generated answers are **3.83× longer** on average (median **5.73×**) than the short scraped reference answers (median `50` words). This length mismatch severely penalizes precision-sensitive n-gram metrics (BLEU and ROUGE F1) — most visibly in `Criminal` (7.52× ratio: lowest ROUGE-1 `0.1398` and BLEU `0.0076`, yet highest MPNet semantic similarity `0.6376`).

---

## 5. Test-Count Correction
In the previous report, *"12 new evaluation requirements"* was conflated with unittest method counts. The exact test inventory executed in `task-1164` (`Ran 27 tests in 9.122s — OK`) was:
- `reproduction/tests/test_evaluate_qa_answers.py`: **3** test methods (covering all 12 numbered requirements)
- `reproduction/tests/test_qa_checkpoint_resume.py`: **8** test methods
- `reproduction/tests/test_qa_generation.py`: **4** test methods
- `reproduction/tests/test_llm_provider.py`: **6** test methods
- `reproduction/tests/test_qa_context_builder.py`: **6** test methods
- **Total executed & passed**: `3 + 8 + 4 + 6 + 6 = 27` test methods.

---

## 6. Detected Discrepancies
- **Numerical / implementation discrepancies**: **None** (all independent recalculations match within `5e-07`).
- **Reporting discrepancy (now corrected)**: Test-count wording in the previous summary (`3` new test methods covering `12` requirements + `24` existing test methods = `27` total).

---

## 7. Final Decision
**VALIDATED (with caveats)**:
- All automated lexical and semantic metrics (`ROUGE-1/2/L`, `Corpus BLEU`, `Sentence BLEU`, corrected `METEOR`, and `MPNet cosine similarity`) are mathematically accurate, deterministically aggregated over `n = 99` (`ts2_q_066` properly excluded as `NaN`), and reproducible.
- **Caveats**: (1) Large generated-vs.-reference length asymmetry (3.83× mean, 5.73× median) depresses BLEU/ROUGE; (2) Automated text metrics do **not** establish legal correctness; (3) Results represent a local `qwen2.5:3b` variant, not the original paper's API LLMs.
