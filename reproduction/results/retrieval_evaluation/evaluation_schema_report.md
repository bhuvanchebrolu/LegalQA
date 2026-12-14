# Task 6 Evaluation Schema Report

## 1. Inspected Source Files and Exact Schemas

### Pilot Cosine Retrieval CSVs (`reproduction/results/pilot/`)
All three files share the identical 15-column schema, `100` rows (`20` questions × `5` ranks), and `0` nulls:
- `reproduction/results/pilot/retrieval_cosine_ailqa_pilot_original_a.csv`
- `reproduction/results/pilot/retrieval_cosine_ailqa_pilot_original_b.csv`
- `reproduction/results/pilot/retrieval_cosine_ailqa_pilot_exp_d.csv`

Columns:
`question_id`, `orig_row_idx`, `question_type`, `question`, `rank`, `chunk_id`, `document_id`, `source_filename`, `document_type`, `chunk_index`, `chunk_start`, `chunk_end`, `cosine_distance`, `cosine_similarity`, `chunk_text`

### Reference Question & Answer Source (`Test Set 2/test_questions_100.csv`)
- Rows: `100` (`20` each across `Anticipatory_bail`, `Criminal`, `Cyber_crime`, `Juvenile`, `Sex_crime`), `0` nulls.
- Columns: `title`, `question`, `answer`, `type`.
- Join key: `orig_row_idx` in the pilot retrieval CSVs maps 1-to-1 to the 0-based row index in `test_questions_100.csv` (verified with exact question text assertion during pool construction).

## 2. Generated Evaluation Artifacts (`reproduction/results/retrieval_evaluation/`)

1. **`retrieval_candidate_pool.csv`** (`295` rows = `300` raw top-5 rows minus `5` exact-text duplicates within the same `question_id`):
   - Columns: `question_id`, `orig_row_idx`, `question`, `category`, `reference_answer`, `candidate_id`, `source_filename`, `document_id`, `document_type`, `chunk_index`, `chunk_start`, `chunk_end`, `chunk_text`, `provenance_configurations`, `provenance_count`.
   - `candidate_id` format: `{question_id}_cand_{sha256(chunk_text)[:12]}` (stable, configuration-independent).
2. **`candidate_provenance.csv`** (`300` rows — preserves every configuration-specific rank and cosine distance):
   - Columns: `question_id`, `candidate_id`, `configuration`, `rank`, `cosine_distance`, `cosine_similarity`, `chunk_id`, `document_id`, `source_filename`, `document_type`, `chunk_index`, `chunk_start`, `chunk_end`.
3. **`human_annotation_template.csv`** (`295` rows — strictly blinded):
   - Columns: `question_id`, `candidate_id`, `question`, `reference_answer`, `source_filename`, `document_type`, `chunk_text`, `relevance_score`, `evidence_support`, `annotator_id`, `annotation_notes`.
   - Contains **no** configuration names, ranks, or cosine distances/similarities; ordered by `(question_id, candidate_id)`.

## 3. Data Integrity & Limitations
- Full `chunk_text` is preserved without truncation (note: `original_a` chunks are unsplit single-line documents up to multi-megabyte lengths, which are preserved verbatim in the CSVs).
- MMR retrieval CSVs in `reproduction/results/pilot/` were intentionally excluded from this primary cosine evaluation framework.
- No annotations have been populated; no final retrieval metrics have been computed.
