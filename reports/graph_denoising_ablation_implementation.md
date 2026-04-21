# Graph denoising ablation — implementation note

Branch: `graph-denoising-ablation`

## What changed (minimal, localized)

1. **`src/finance_graph/graph_pipeline.py`**
   - Added `filter_edges_for_graph_traversal(edges, question)`.
   - **Dropped from traversal only** (disk `graph_edges.jsonl` unchanged):
     - Relations `metric_category` and `risk_category` (low-value shared terminals).
   - **Gated** relations `has_cik` and `has_ticker`: included only when the question text matches a small identifier-intent regex (`cik`, `ticker`, `stock symbol`, etc., case-insensitive).

2. **`scripts/run_retrieval.py`**
   - For each question, builds `filtered_edges` → `seed_entities` → `k_hop_paths` for that question only.
   - Text retrieval, hybrid fusion, and eval scripts are unchanged.

## What did not change

- JSON Schemas and all artifact formats on disk.
- `build_demo_artifacts.py`, chunk files, edge files, and `frozen_questions.jsonl`.
- `run_eval.py`, `retrievers.py`, and scoring logic.
- No embeddings, GNNs, or retrieval algorithm redesign beyond the filtered edge list used for path enumeration.
