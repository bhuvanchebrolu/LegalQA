# Human Annotation Guidelines — Full-Corpus AILQA Retrieval Evaluation (768 Candidates)

## 1. Scope & Independence
- **Pool**: All 768 unique retrieved candidates across 100 Indian legal questions (`ts2_q_001` through `ts2_q_100`) from AILQA Test Set 2.
- **Files**:
  - Annotator 1: `annotator_1_full.csv` (use a consistent `annotator_id`, e.g., `ann_01`)
  - Annotator 2: `annotator_2_full.csv` (use a consistent `annotator_id`, e.g., `ann_02`)
- **Independence**: Both annotators must score all 768 candidates independently without viewing or discussing each other's labels before reconciliation/adjudication.
- **Blinding**: Files contain no retrieval method (`cosine`/`mmr`), rank, similarity, distance, or provenance information. Candidates within each question are ordered by deterministic hash (`candidate_id`), not rank. Judge every row independently.

---

## 2. Exact Accepted Values (Validator Schema)
Validated by `reproduction/src/validate_retrieval_annotations.py`:

| Column | Required? | Exact Accepted Values |
| :--- | :--- | :--- |
| `relevance_score` | Yes | Integer: `0`, `1`, `2`, or `3` |
| `evidence_support` | Yes | Exact lowercase string: `supports`, `partially supports`, `contradicts`, or `insufficient information` |
| `annotator_id` | Yes | Non-empty string (e.g., `ann_01`, `ann_02`), consistent across all rows |
| `annotation_notes` | Optional | Free text for uncertainty, truncation, or legal discrepancies |

Do **not** modify `question_id`, `candidate_id`, `question`, `reference_answer`, `source_filename`, `document_type`, or `chunk_text`, and do not add, remove, or rename columns.

---

## 3. Relevance Scale (`relevance_score`)
Relevance is judged **against the user's legal question** (how useful the passage is for answering the question under Indian law):

- **`0` — Irrelevant**: Unrelated topic, wrong legal domain, or boilerplate with no bearing on the question.
- **`1` — Weak topical connection with little answer value**: Shares broad keywords or general area of law, but does not meaningfully help answer the specific question.
- **`2` — Useful but incomplete information**: Addresses part of the question, provides useful legal context or a closely related rule, but is incomplete on its own. (Binary relevance threshold: `relevance_score >= 2`.)
- **`3` — Direct and substantive answer to the question**: Directly addresses the core legal issue with applicable statutory provisions, binding judicial principles, or concrete procedural guidance.

---

## 4. Evidence Support (`evidence_support`)
Evidence support is judged **against the legally correct answer** under Indian law (whether the passage supplies verifiable legal grounding):

- **`supports`**: Contains concrete legal authority (statutory text, binding precedent, or clear legal rule) that directly establishes a legally correct answer to the question.
- **`partially supports`**: Provides partial legal basis or supports one aspect of the legally correct answer while leaving other essential elements unaddressed.
- **`contradicts`**: Directly contradicts the legal premise of the question or states a legal rule opposite to the reference answer.
- **`insufficient information`**: Does not provide enough legal substance to support or contradict the legally correct answer (including off-topic passages, vague commentary, or truncated excerpts).

---

## 5. Mandatory Decision Rules
1. **Do not assume the reference answer is legally correct.** Reference answers in Test Set 2 are scraped informal Q&A responses and may contain legal errors or omissions.
2. **Read the question and passage before consulting the reference answer.** Use `reference_answer` only as a secondary orientation aid, never as unquestionable ground truth.
3. **A passage correcting an erroneous premise can be highly relevant and labelled `contradicts`.** If a Supreme Court judgment or statute states accurate Indian law that refutes an erroneous premise in the question or an erroneous `reference_answer`, assign `relevance_score = 3` (or `2` if partial) and `evidence_support = contradicts`, and explain the discrepancy in `annotation_notes`.
4. **Do not automatically give a statutory passage score `3` merely because it quotes a relevant provision.** Score `3` only if the quoted text substantively answers the specific legal question; if it lacks operative provisos, context, or only partially addresses the issue, score `2` (or `1` if merely adjacent).
5. **Distinguish a court's holding from arguments reproduced in a judgment.** Counsel's submissions or lower-court contentions quoted in a judgment are not the court's holding; do not treat reproduced arguments as authoritative support unless the court adopts them.
6. **Do not label distinguishable cases as contradictions.** A judgment reaching a different outcome on different facts or a different statutory provision is not a contradiction—score it `1` (or `0`) with `insufficient information` unless it directly states an opposing legal rule.
7. **Mark incomplete or truncated evidence as `insufficient information` where it cannot establish the legal position.** A chunk that is on-topic (`relevance_score = 2`) but cuts off before stating the holding or operative rule should receive `evidence_support = insufficient information` (note `"truncated"` in `annotation_notes`).
8. **Explain uncertainty in `annotation_notes`.** Flag borderline relevance scores, statutory discrepancies, reproduced arguments vs. holdings, and truncation artifacts.
9. **Adjudication for two-annotator disagreements**: The evaluator aggregates multi-annotator relevance using the unrounded float median (so a `1` vs `2` split yields `1.5 < 2`). Disagreements straddling the relevance threshold (`2`) should be adjudicated before final evaluation.
