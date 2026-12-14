# AILQA — Answer Quality Evaluation Readiness Audit & Experimental Design

> **Scope**: Read-only audit and experimental design for evaluating the completed 100-question Test Set 2 local-model QA generation (`qwen2.5:3b`, MMR top-2, `original_stage2_rag` v1.0). No answer-quality metrics were calculated, no models were downloaded, and no source or generated files were modified.

---

## 1. Original Evaluation Methodology
Inspected from `Codes/metric.ipynb`, `Codes/Codes/metric.ipynb`, `Codes/Codes/auto_evaluation.ipynb`, and `Codes/Codes/average_metric_values.ipynb`:

| Metric | Original Source | Inputs & Tokenization | Aggregation | Correct in Original? | Local CPU Reproducible? | Required Deviations / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ROUGE-1 / 2 / L** | `Codes/metric.ipynb` (`rouge_score.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)`) | `(generated, reference)` F1 (`fmeasure`) | Arithmetic mean | Yes (F1 is symmetric) | Yes (after `pip install rouge-score`) | Install `rouge-score` in `reproduction\venv`; report mean + std + category breakdown. |
| **BLEU** | `Codes/metric.ipynb` (`nltk.translate.bleu_score.sentence_bleu([reference_tokens], text_tokens)`) | `nltk.word_tokenize()` on generated & reference | Arithmetic mean | Yes (default 4-gram weights, no smoothing) | Yes (`nltk 3.10.4` installed) | Report both original unsmoothed `sentence_bleu` and smoothed (`SmoothingFunction().method1`) to avoid zero-score artifacts on short n-grams. |
| **METEOR** | `Codes/metric.ipynb` (`nltk.translate.meteor_score.meteor_score([text_tokens], reference_tokens)`) | Lowercased `word_tokenize()` tokens | Arithmetic mean | **NO — BUG**: arguments are swapped! NLTK expects `meteor_score(references, hypothesis)`, i.e. `ms([reference_tokens], text_tokens)`. | Yes (`nltk 3.10.4` + `wordnet`) | **Primary**: corrected `meteor_score([reference_tokens], text_tokens)`. Optionally log original-swapped value separately for exact notebook parity only. |
| **MPNet Cosine Similarity** | `Codes/metric.ipynb` (`SentenceTransformer('sentence-transformers/all-mpnet-base-v2')`) | Dense 768-dim embeddings of `(generated, reference)` | Arithmetic mean of cosine similarity | Yes | Yes (`sentence-transformers 6.3.0` installed; model ~420 MB, CPU-feasible) | Pin exact HF revision after download approval; run CPU `float32` inference. |
| **GPT-4 QA Judge** | `Codes/Codes/auto_evaluation.ipynb` (`load_evaluator("qa", llm=ChatOpenAI(model="gpt-4"))`) | `(question, reference, prediction)` | Binary `CORRECT`/`INCORRECT` | Depends on OpenAI API | **No** (requires paid `OPENAI_API_KEY`) | Out of scope for local CPU-only reproduction; must not be fabricated. |
| **Human Expert Rating** | Manual 1–5 scale (`score` column) | Legal expert review | Mean & distribution | Manual | **No** (requires human legal experts) | Out of scope for automated evaluation; must not be fabricated. |

---

## 2. Reference-Answer Source & Completeness Audit
- **Exact source**: `Test Set 2/test_questions_100.csv` (columns: `question`, `answer`, `type`).
- **Completeness**: `100 / 100` rows present, `100` unique questions, `100 / 100` non-empty reference answers, `0` duplicates, `0` missing values.
- **Category distribution**: Perfectly balanced across 5 Indian legal categories (20 questions each):
  - `Anticipatory_bail`: 20
  - `Criminal`: 20
  - `Cyber_crime`: 20
  - `Juvenile`: 20
  - `Sex_crime`: 20
- **Alignment verification**: Joined `qwen2_5_3b_full_test_set_2.csv` to `test_questions_100.csv` on `question_id` (`ts2_q_001`–`ts2_q_100`) **and** verified exact string equality of `question` text across all `100 / 100` rows (`exact_q_text_match: True`). Alignment does not rely merely on row position.

---

## 3. Generation Output Validation
Inspected `reproduction/results/qa_pipeline/generation/qwen2_5_3b_full_test_set_2/`:
- `qwen2_5_3b_full_test_set_2.csv`: `100` unique question IDs in exact original order (`ts2_q_001`–`ts2_q_100`).
- **Valid completed answers**: **`99 / 100`** (`generation_status == "ok"`, `done_reason == "stop"`, non-empty, backed by 99 atomic v2.0 checkpoints).
- **Incomplete question**: **`1 / 100`** — `ts2_q_066` (category: `Cyber_crime`, `done_reason == "length"`, `eval_count == 1024`), recorded in `qwen2_5_3b_full_test_set_2_errors.csv` and excluded from valid checkpoints.
- **Provenance**: `200` rows (`2` per question across all `100` questions) in `qwen2_5_3b_full_test_set_2_provenance.csv`.
- **Metadata & Fingerprint**: `v2.0` fingerprint `1f18f0f1d43e6b8bb2e5f40a210a4fcfae354378847f4068d4d61b05c9936f7b`, `qwen2.5:3b` digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, ChromaDB `130,085` chunks before and after.

---

## 4. Evaluation Dataset & Metric Implementation Design
- **Deterministic Evaluation Dataset** (`reproduction/results/qa_pipeline/evaluation/qwen2_5_3b_eval_dataset.csv`):
  - Join `qwen2_5_3b_full_test_set_2.csv` + `test_questions_100.csv` on `question_id` with hard assertion that `question_gen.strip() == question_ref.strip()`.
  - Columns: `question_id`, `question`, `category`, `generated_answer`, `reference_answer`, `generation_status`, `done_reason`, `eval_included` (`True` for 99 complete rows, `False` for `ts2_q_066`), `retrieval_method`, `context_top_k`, `provenance_chunk_ids`.
  - **Valid denominators**: Overall **`n = 99`** (explicitly reported as `99 / 100`, excluding `ts2_q_066` rather than scoring it as `0.0`); Category-wise **`n = 20`** for `Anticipatory_bail`, `Criminal`, `Juvenile`, `Sex_crime`, and **`n = 19`** for `Cyber_crime`.
- **Environment dependencies to install/verify before execution**:
  - `nltk 3.10.4` (installed — verify `punkt_tab` and `wordnet` corpora locally).
  - `sentence-transformers 6.3.0`, `scikit-learn 1.9.1`, `scipy 1.17.1` (installed).
  - `rouge-score`: **not yet installed** (`pip install rouge-score` required in `reproduction\venv`).
  - `sentence-transformers/all-mpnet-base-v2`: requires download approval (~420 MB) if not already cached.

---

## 5. Identified Bugs & Methodological Deviations
1. **METEOR argument-order bug in original notebook**: `Codes/metric.ipynb` calls `ms([text_tokens], reference_tokens)` (swapping hypothesis and reference). Our primary implementation will use the **corrected** NLTK call `meteor_score([reference_tokens], text_tokens)` and clearly document this deviation.
2. **Local-model variant**: Evaluated answers come from `qwen2.5:3b` (local CPU) rather than the paper's API-based `Mixtral-8x7B`, `Llama3-70B`, or `GPT-3.5-Turbo`.
3. **Reference-answer quality caveat**: Test Set 2 reference answers are scraped informal Q&A responses (some containing legal inaccuracies, as observed in `ts2_q_001`), so lexical/semantic overlap with `reference_answer` measures alignment with the benchmark reference, **not** authoritative legal correctness.

---

## 6. Human & LLM Evaluation Limitations
- **GPT-4 LLM-as-judge**: Unavailable without a paid OpenAI API key; not fabricated.
- **Human expert ratings (1–5 scale)**, **human evidence-support judgments**, and **inter-annotator agreement**: Require independent human legal annotators (already prepared in `reproduction/results/full_corpus_evaluation/full_annotation/`); not fabricated.

---

## 7. Recommended Evaluation Protocol
1. Build the joined evaluation dataset with strict `question_id` + `question`-text alignment checks and explicit `eval_included` flag (`99 / 100` valid, `ts2_q_066` excluded).
2. Compute per-question and aggregate (mean, std, median, 95% bootstrap CI with `seed=42`) **ROUGE-1**, **ROUGE-2**, **ROUGE-L**, **BLEU** (original unsmoothed + smoothed), **METEOR** (corrected order), and **MPNet cosine similarity** (`all-mpnet-base-v2`).
3. Report both overall (`n = 99`) and category-wise (`20/20/19/20/20`) tables, plus explicit disclaimer that automated metrics do not establish legal correctness.

---

## 8. Exact Next Implementation Milestone
1. Obtain approval to install `rouge-score` (and download `all-mpnet-base-v2` / NLTK `wordnet` & `punkt_tab` if missing).
2. Implement `reproduction/src/evaluate_qa_answers.py` + offline unit tests `reproduction/tests/test_evaluate_qa_answers.py`.
3. Run evaluation on `qwen2_5_3b_full_test_set_2.csv` (`n = 99` valid) and export per-question scores, category-wise summaries, and final evaluation report under `reproduction/results/qa_pipeline/evaluation/`.
