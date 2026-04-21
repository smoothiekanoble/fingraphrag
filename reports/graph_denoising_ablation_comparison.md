# Graph denoising ablation — before vs after

Same frozen benchmark: **13 questions**, same `frozen_questions.jsonl`, same eval logic, same text chunks and graph edges on disk.

## Metrics (artifacts/eval/)

| System | Metric | Before ablation | After ablation |
|--------|--------|-----------------|----------------|
| text | hit@5 / hit@10 / evidence@5 | 0.6923 / 0.6923 / 0.0 | 0.6923 / 0.6923 / 0.0 |
| **graph** | hit@5 / hit@10 / evidence@5 | **0.5385 / 0.5385 / 0.1923** | **0.6923 / 0.6923 / 0.3077** |
| hybrid | hit@5 / hit@10 / evidence@5 | 0.6923 / 0.6923 / 0.0 | 0.6923 / 0.6923 / 0.0 |

Snapshots:
- Before: `artifacts/eval/results_table_before_graph_denoising_ablation.csv`
- After: `artifacts/eval/results_table.csv`

## Interpretation (graph-only and hybrid)

- **Graph-only:** `hit@5` and `hit@10` increased from **0.5385 → 0.6923** (matches text baseline on this slice). `evidence_overlap@5` increased **0.1923 → 0.3077**, consistent with less generic path crowding from category and cross-hub hops.
- **Hybrid:** Hit metrics unchanged at **0.6923**; `evidence_overlap@5` remains **0.0** because hybrid top-k `item_id`s still rarely align with gold `chunk_id` / `edge_id` pairs under the unchanged lexical fusion and overlap metric.

## Conclusion

Minimal traversal-time denoising **improved graph-only usefulness** on this benchmark without touching schemas, data, questions, or eval code. **Hybrid** did not move on hit or evidence-overlap in this run; investigating hybrid evidence alignment would be a separate, still-local experiment if desired.
