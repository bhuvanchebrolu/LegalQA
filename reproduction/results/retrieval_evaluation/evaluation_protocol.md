# Human-Judged Retrieval Evaluation Protocol — AILQA Pilot

## 1. Scope
- **Configurations compared** (cosine retrieval only; MMR kept separate):
  - `original_a`: `CharacterTextSplitter(chunk_size=5000, chunk_overlap=150)` (default `sep='\n\n'`).
  - `original_b`: `CharacterTextSplitter(separator='.', chunk_size=1000, chunk_overlap=250)`.
  - `exp_d`: Recursive sentence-aware splitter (`chunk_size=1500, chunk_overlap=150`).
- **Evaluation set**: 20 stratified questions from `Test Set 2/test_questions_100.csv` (4 per category: `Anticipatory_bail`, `Criminal`, `Cyber_crime`, `Juvenile`, `Sex_crime`), evaluated over the 45-document pilot corpus.
- **Blinding**: Annotators judge deduplicated candidates in `human_annotation_template.csv` without seeing configuration names, ranks, or cosine distances. Configuration mappings live exclusively in `candidate_provenance.csv`.
- **No premature scoring**: Final metrics are computed **only after** human annotations are complete and pass `validate_retrieval_annotations.py`.

## 2. Retrieval & Evidence Metrics (at $k = 5$)
Binary relevance threshold for binary metrics: **`relevance_score >= 2`**.

1. **Precision@5**:
   $$\text{Precision@5}(q) = \frac{1}{5} \sum_{i=1}^{m} \mathbb{I}[\text{rel}_i \ge 2]$$
   where $m \le 5$ is the number of unique candidates in the configuration's top-5 list after exact-text deduplication. Keeping fixed denominator $5$ prevents rewarding duplicate passages within a single ranking.
2. **Pooled Recall@5**:
   $$\text{Pooled Recall@5}(q) = \frac{\sum_{i=1}^{m} \mathbb{I}[\text{rel}_i \ge 2]}{R_{\text{pool}}(q)}$$
   where $R_{\text{pool}}(q)$ is the number of unique pooled candidates for question $q$ judged `relevance_score >= 2` across the union of top-5 results from `original_a`, `original_b`, and `exp_d`.
   - **Important**: **Pooled Recall@5 is NOT corpus-wide recall.** Unretrieved relevant passages in the 45-document pilot (or the 7,221-document full corpus) are unobserved. Questions with $R_{\text{pool}}(q) = 0$ are assigned `NaN` and excluded from the mean Pooled Recall@5 (with $n$ reported explicitly).
3. **MRR (Mean Reciprocal Rank)**:
   $$\text{RR}(q) = \begin{cases} 1 / r_1 & \text{if at least one } \text{rel}_i \ge 2 \text{ appears at best rank } r_1 \le 5 \\ 0 & \text{otherwise} \end{cases}$$
4. **nDCG@5**:
   $$\text{DCG@5}(q) = \sum_{i=1}^{m} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG@5}(q) = \frac{\text{DCG@5}(q)}{\text{IDCG@5}_{\text{pool}}(q)}$$
   where $\text{IDCG@5}_{\text{pool}}(q)$ is computed from the top-5 highest `relevance_score` values in the question's pooled candidates (0 if $\text{IDCG@5}_{\text{pool}}(q) = 0$).
5. **Hit Rate@5**: $\mathbb{I}[\exists\, i \le m : \text{rel}_i \ge 2]$.
6. **Evidence-Support & Error Rates** (computed over the $m$ unique top-5 candidates):
   - **Strict evidence-support rate**: fraction labeled `supports`.
   - **Inclusive evidence-support rate**: fraction labeled `supports` or `partially supports`.
   - **Contradiction rate**: fraction labeled `contradicts`.
   - **Insufficient-information rate**: fraction labeled `insufficient information`.

### Handling Fewer Than 5 Unique Results After Deduplication
If exact-text deduplication reduces a configuration's top-5 list for question $q$ to $m < 5$ unique candidates:
- Each unique candidate is kept at its **best (lowest) rank** so duplicates are never double-counted.
- `Precision@5` retains denominator `5`; `DCG@5` sums over the $m$ unique positions; `Hit Rate@5` and `MRR` evaluate over the $m$ unique positions; evidence rates divide by $m$ (logged via `unique_candidates_in_top_k`).

## 3. Inter-Annotator Agreement (Multi-Annotator Runs)
- **Ordinal relevance (`relevance_score`, `0–3`)**: **Quadratic weighted Cohen's kappa** ($\kappa_w$), which penalizes larger ordinal disagreements more heavily than adjacent-level disagreements.
- **Nominal evidence labels (`evidence_support`, 4 categories)**: **Unweighted Cohen's kappa** ($\kappa$) plus raw **percent agreement** (appropriate because `contradicts` vs `insufficient information` vs `supports` are nominal, not strictly ordinal).

## 4. Statistical Comparison Protocol
Across all 3 pairwise configuration comparisons (`original_a vs original_b`, `original_a vs exp_d`, `original_b vs exp_d`) paired by `question_id` ($N = 20$):
- **Effect-size uncertainty**: **Paired bootstrap 95% confidence intervals** (10,000 resamples over questions, deterministic seed `42`) on the mean paired difference $(B - A)$.
- **Primary hypothesis test**: **Two-sided Wilcoxon signed-rank test** (non-parametric; does not assume normality of bounded IR metrics on $N = 20$).
- **Secondary hypothesis test**: **Two-sided paired t-test** (reported only as a secondary parametric check where paired differences are approximately symmetric).
- **Multiple-comparison control**: **Holm-Bonferroni step-down correction** applied across the 3 pairwise comparisons per metric (`wilcoxon_p_holm`, `ttest_p_holm`).
