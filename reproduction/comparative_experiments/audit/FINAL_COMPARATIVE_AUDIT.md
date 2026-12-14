# Independent Final Audit — AILQA 2 × 2 Comparative RAG Experiments

## 1. Executive Summary
An independent, read-only audit (Audits A–G) was performed on the completed 2 × 2 comparative RAG experiment (`E1: cosine_top2`, `E2: cosine_top5`, `E3: mmr_top2`, `E4: mmr_top5`, 400 generations total using `qwen2.5:3b` and `original_stage2_rag` v1.0). All completeness, provenance, numerical, statistical, identity, and baseline-integrity checks passed with **zero discrepancies**.

**Final Audit Decision**: **`VALIDATED WITH CAVEATS`**

---

## 2. Experiment Completeness (Audit A)
- All 4 configurations exist in isolated directories under `reproduction/results/qa_pipeline/comparative/`.
- Every configuration contains exactly `100` unique Test Set 2 question IDs (`ts2_q_001`–`ts2_q_100`) in original dataset order, with `0` duplicates.
- Verified exact valid denominators and checkpoint counts:
  - **E1 (`cosine_top2`)**: `100` valid, `0` excluded, `100` checkpoints
  - **E2 (`cosine_top5`)**: `100` valid, `0` excluded, `100` checkpoints
  - **E3 (`mmr_top2`)**: `98` valid, `2` excluded, `98` checkpoints
  - **E4 (`mmr_top5`)**: `96` valid, `4` excluded, `96` checkpoints
- All 6 excluded rows across E3/E4 have `NaN` across all 6 per-question metric columns (never coerced to `0.0`).

---

## 3. Dataset & Category Consistency
- All 100 questions align 1-to-1 with `Test Set 2/test_questions_100.csv` across all 5 balanced categories (`20` each in `Anticipatory_bail`, `Criminal`, `Cyber_crime`, `Juvenile`, `Sex_crime`), with category denominators adjusted strictly for excluded rows (`E3`: `19` in `Anticipatory_bail` and `Cyber_crime`; `E4`: `19` in `Anticipatory_bail`, `Cyber_crime`, `Juvenile`, and `Sex_crime`).

---

## 4. Retrieval & Provenance Verification (Audit B)
- **E1 (`cosine_top2`)**: `200` provenance rows (`2` per question), `0` missing IDs/filenames.
- **E2 (`cosine_top5`)**: `500` provenance rows (`5` per question), `0` missing IDs/filenames.
- **E3 (`mmr_top2`)**: `200` provenance rows (`2` per question), `0` missing IDs/filenames.
- **E4 (`mmr_top5`)**: `500` provenance rows (`5` per question), `0` missing IDs/filenames.
- Retrieval method and `top_k` metadata match every configuration; prompt context uses newline-joined passage text without filenames or metadata.

---

## 5. Evaluation Implementation & Independent Numerical Recalculation (Audit C)
- Verified `evaluate_qa_answers.py`: ROUGE-1/2/L F1 (`use_stemmer=True`, target=reference), corrected METEOR (`meteor_score([ref_toks], hyp_toks)`), primary Corpus BLEU (`SmoothingFunction().method1`) computed over valid corpora separately from Sentence BLEU, and `all-mpnet-base-v2` (revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`, CPU `float32`).
- Independent recalculation (`INDEPENDENT_METRIC_CHECKS.csv`, **28 / 28 checks passed**): all means, standard deviations, and mean answer word counts match `COMPARATIVE_RESULTS.csv` within `< 1e-5`.

---

## 6. Statistical Validation (Audit D)
- Verified `PAIRED_STATISTICAL_TESTS.csv` (`28` tests = `7` metrics × `4` primary contrasts).
- Per-question metrics use paired bootstrap 95% CIs (`10,000` resamples, `seed=42`), Wilcoxon signed-rank, paired t-tests, and Holm-Bonferroni correction.
- `corpus_bleu_smoothed` (`4` rows) uses paired bootstrap resampling (`2,000` resamples) recomputing `corpus_bleu` per resample (`wilcoxon_stat` is `NaN` — no per-question Wilcoxon test misapplied).
- All 28 Holm-adjusted p-values are `>= 0.05` (`min p_holm = 0.212881`). Note: failure to reject the null hypothesis does **not** prove equivalence or absence of meaningful legal-quality differences.

---

## 7. Failure Analysis (Audit E — `FAILURE_ANALYSIS.csv`)
Total incomplete/failed generations: **`6 / 400` (`1.5%`)**, all under MMR:

| Config | Question ID | Category | Failure Type | Status / `done_reason` | Prompt Tokens | Output Tokens | Latency (s) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `mmr_top2` | `ts2_q_012` | `Anticipatory_bail` | `timeout` (`> 180s`) | `error` / `""` | — | — | 0.0 |
| `mmr_top2` | `ts2_q_066` | `Cyber_crime` | `truncated_max_tokens` | `ok` / `length` | 792 | 1,024 | 146.803 |
| `mmr_top5` | `ts2_q_003` | `Anticipatory_bail` | `timeout` (`> 180s`) | `error` / `""` | — | — | 0.0 |
| `mmr_top5` | `ts2_q_034` | `Juvenile` | `truncated_max_tokens` | `ok` / `length` | 1,997 | 1,024 | 168.271 |
| `mmr_top5` | `ts2_q_049` | `Sex_crime` | `timeout` (`> 180s`) | `error` / `""` | — | — | 0.0 |
| `mmr_top5` | `ts2_q_066` | `Cyber_crime` | `truncated_max_tokens` | `ok` / `length` | 1,851 | 1,024 | 163.401 |

- **Observed patterns** (descriptive only, not causal): `3` CPU timeouts (`>180s`) and `3` `1,024`-token truncations (`done_reason=length`), distributed across 4 categories. `ts2_q_066` truncated across both MMR configs as well as the frozen baseline. Zero empty answers or crashes.

---

## 8. Model, Prompt & Configuration Identity (Audit F)
- All 4 configurations matched exact `qwen2.5:3b` digest (`357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`), `original_stage2_rag` v1.0 (`de1c927ea4772d7c2e7856894bd47d0e0cef0711768627382ed8772d4da3698e`), `temperature=0.0`, `max_output_tokens=1024`, and pinned embedding revision `b33106f585b9ce46904ad7443a3b52b7a63e231c`.
- All 4 `v2.0` experiment fingerprints are distinct (`all_4_fingerprints_distinct: True`).

---

## 9. Baseline & Corpus Integrity (Audit G — `INTEGRITY_VERIFICATION.json`)
- All **`8 / 8`** protected baseline SHA-256 hashes match `baseline_integrity_hashes.json`.
- ChromaDB `ailqa_full_corpus_exp_d` contains **`130,085` chunks** with unchanged metadata.
- Original notebooks, datasets, and prompts remain untouched.

---

## 10. Limitations & Threats to Validity
1. **Incomplete generations**: 6/400 MMR generations (3 timeouts, 3 token-limit truncations) were excluded from metric denominators.
2. **Length asymmetry**: Generated answers (~332 words) are ~3.8× longer than scraped reference answers (~87 words), depressing precision-sensitive lexical metrics (BLEU/ROUGE).
3. **Non-significance ≠ equivalence**: Lack of statistical significance (`p_holm >= 0.2129`) does not prove the configurations are equivalent.
4. **No legal correctness claim**: Automated text/embedding overlap does not measure legal accuracy, grounding, or hallucination rate; human legal evaluation is required.

---

## 11. Final Audit Decision
**`VALIDATED WITH CAVEATS`** — The comparative experiment is numerically accurate, statistically sound, fully reproducible, and preserves baseline/corpus integrity, and can be reliably reported in the final research document alongside the caveats documented in Section 10.
