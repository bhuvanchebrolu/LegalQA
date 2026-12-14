# Human Annotation Guidelines — AILQA Retrieval Evaluation

## 1. Purpose and Blinding Rules
You are evaluating candidate legal passages retrieved for 20 Indian legal questions drawn from AILQA Test Set 2.
- The annotation file (`human_annotation_template.csv`) is **blinded**: it contains no chunking configuration names, no retrieval ranks, and no cosine similarity/distance scores.
- Candidates within each question are ordered by a deterministic hash (`candidate_id`), **not** by retrieval rank.
- **Judge every passage independently** based strictly on the legal question and the passage text. Do not assume earlier rows are more relevant.

## 2. How to Use the Reference Answer
- The `reference_answer` column (from `Test Set 2/test_questions_100.csv`) is provided as an **evaluation aid** to help orient you on the legal topic and expected issues.
- **Do not treat `reference_answer` as unquestionable legal truth.** Reference answers are scraped legal Q&A responses and may omit statutory citations, be informal, or contain inaccuracies. If a retrieved Indian statute or Supreme Court judgment directly and accurately addresses the legal question, judge it on its legal merit even if its wording differs from `reference_answer`.

## 3. Relevance Scale (`relevance_score` — integer `0`, `1`, `2`, or `3`)
Rate how useful the retrieved passage is for answering the user's legal question under Indian law:
- **`0` — Irrelevant**: Unrelated topic, wrong legal domain, or noise/boilerplate with no bearing on the question.
- **`1` — Topical but not useful**: Mentions the same broad area of law (e.g., bail, IPC, CrPC, cyber crime) or related keywords, but does not address the specific legal issue or procedure asked.
- **`2` — Partially relevant**: Addresses part of the question, provides relevant background/statutory context, or covers a closely related legal rule, but is incomplete on its own.
- **`3` — Highly relevant**: Directly addresses the core legal question with specific applicable statutory provisions, judicial principles, or procedural guidance.

## 4. Evidence Support (`evidence_support` — exact lowercase string)
Independently rate the evidential relationship between the passage and answering the question accurately:
- **`supports`**: The passage contains concrete legal authority (statutory text, binding precedent, or clear legal rule) that directly supports a correct answer to the question.
- **`partially supports`**: The passage provides partial legal basis or supports one aspect of the answer, while leaving other key elements unaddressed.
- **`contradicts`**: The passage directly contradicts the legal premise of the question or states a legal rule opposite to the reference answer (note the discrepancy in `annotation_notes`).
- **`insufficient information`**: The passage does not provide enough legal substance to support or contradict an answer (including off-topic passages and vague/truncated excerpts).

## 5. Difference Between Relevance and Evidence Support
- **Relevance (`0–3`)** measures **retrieval utility / topical alignment** with the user's question (whether a legal researcher would want this passage in the top-5 results).
- **Evidence support** measures **epistemic grounding** — whether the passage actually supplies verifiable legal backing for an answer.
- Examples of how they differ:
  - A passage discussing the exact legal issue (`relevance_score = 2`) may be cut off before stating the operative rule (`evidence_support = insufficient information`).
  - A statutory section that directly refutes an erroneous claim in `reference_answer` can be **`relevance_score = 3`** and **`evidence_support = contradicts`** (explain in `annotation_notes`).
  - A general commentary on bail (`relevance_score = 1`) typically has **`evidence_support = insufficient information`**.

## 6. Required Fields and Formatting
- Fill `relevance_score` (`0`, `1`, `2`, or `3`), `evidence_support` (one of the 4 exact lowercase strings), and `annotator_id` (a consistent identifier such as `ann_01`) for **every row**.
- Use `annotation_notes` (optional) to flag truncation artifacts, statutory discrepancies, or borderline cases.
- Do not modify `question_id`, `candidate_id`, `chunk_text`, or add/rename columns.
