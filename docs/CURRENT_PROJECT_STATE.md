# Current Project State

Concise handoff for future Cursor sessions and agents. **Authoritative scope** remains `PROJECT_CHARTER.md` (last updated **2026-05-05**).

## 2026-07-07 autonomous GraphRAG result update

On branch `codex/autonomous-graph-rag-proof`, the retrieval comparison now empirically supports the graph-seeded hybrid over a strengthened text-only TF-IDF baseline on the 50-question MultiHop evidence subset. The current k=20 headline metrics are: text-only recall **0.820**, hybrid graph-seeded recall **0.967**, KG-linked oracle recall **1.000**; all-gold recovery is **0.60**, **0.92**, and **1.00**, respectively. The paired hybrid-minus-text recall@20 delta is **+0.147** with bootstrap 95% CI **[0.090, 0.207]**. The hybrid is still not hidden-edge KG traversal; it is non-oracle graph-seeded lexical reranking using entity/path seeds and corpus ticker metadata.

Answerability was added via `scripts/run_rag_answerability_eval.py`. At k=20, graph-seeded RAG improves answer-number recall in retrieved context from **0.864** to **0.907** and entity recall from **0.690** to **0.765** versus text-only RAG; paired bootstrap CIs are positive for both metrics. A small `distilgpt2` generation sanity check shows GPT-2-family decoding remains weak for synthesis, so the defensible claim is that GraphRAG supplies better multi-hop evidence and answer-bearing context than conventional text-only RAG. A small `Qwen/Qwen2.5-0.5B-Instruct` generation sanity check is more encouraging: on six questions, generated token F1 improves from **0.053** to **0.103** and generated number recall improves from **0.075** to **0.298** with graph-seeded context.

## 2026-07-08 controlled GPT generation evaluation

`scripts/run_gpt_rag_generation_comparison.py` now runs a controlled end-to-end generation comparison over the **50-question FinReflectKG-MultiHop evidence subset**. It compares four arms with the same prompt, generator, deterministic decoding, k, and context budget: closed-book, conventional text-only RAG, graph-seeded GraphRAG-style RAG, and oracle RAG. The completed headline run used **OpenAI Chat Completions / `gpt-4o-mini`**, temperature **0.0**, max generated tokens **80**, k **5**, and a **900 whitespace-token** context budget.

Headline result: graph-seeded GraphRAG-style RAG improved **generated number recall** from **0.1688** for conventional text-only RAG to **0.2745**, a **62.7% relative lift**. The paired GraphRAG-minus-text-only delta is **+0.1058** with bootstrap 95% CI **[0.0337, 0.1879]** over 50 paired questions. Generated token F1 also improved from **0.1047** to **0.1581** with paired delta **+0.0534** and 95% CI **[0.0165, 0.0945]**. Oracle RAG remains a non-deployable upper bound with generated number recall **0.4506**.

Safe resume bullet: **Built a GraphRAG-style financial QA system that improved generated number recall by 62.7% over conventional RAG using the same GPT-4o-mini generator.**

Do not claim production-grade financial QA, full graph traversal, full SEC-corpus search, or global proof beyond this 50-question benchmark subset. The deployed non-oracle arm is graph-seeded lexical reranking, not learned graph traversal.

Primary artifacts:

- `artifacts/reports/gpt_rag_generation_comparison.md`
- `artifacts/reports/gpt_rag_generation_comparison.json`
- `artifacts/results/gpt_rag_generation_metrics.csv`
- `artifacts/results/gpt_rag_generation_traces.csv`
- `artifacts/reports/retrieval_leakage_audit.md`
- `artifacts/reports/retrieval_ablation_report.md`

Reproduction command:

```powershell
$env:OPENAI_API_KEY=[Environment]::GetEnvironmentVariable('OPENAI_API_KEY','User')
$env:OPENAI_MODEL='gpt-4o-mini'
python scripts/run_gpt_rag_generation_comparison.py --generator openai --limit 50 --k 5 --context-budget-tokens 900 --max-input-tokens 1400 --max-new-tokens 80 --cost-report-step-usd 0.005
```

## Next phase (retrieval experiment design)

The active design reference for the retrieval study is **`docs/RETRIEVAL_EXPERIMENT_DESIGN.md`** (corpus choice Option B, three systems, metrics, leakage rules). **After that doc is reviewed**, the first implementation steps should be: **(1)** build the full-555 MultiHop chunk corpus artifact, **(2)** implement the **text-only lexical baseline**—then oracle hybrid and metrics per the design doc.

## Current branch

`multihopqa-primary-benchmark` (local repo under the term-project folder; **no upstream** configured yet—verify with `git branch -vv` / `git remote -v` after you add a remote).

## Primary benchmark

**FinReflectKG-MultiHop** released QA JSON: [`finreflectkg/finreflectkg-multihopqa`](https://github.com/finreflectkg/finreflectkg-multihopqa) → `final_master_dataset.json` (555 questions; 290×2-hop, 265×3-hop). Imported copy: `data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json` (**gitignored**).

## Primary evaluation goal

**Evidence retrieval / evidence tracing** against **gold hop chunks** in `path_data` (not strict exact-match on the prose answer). Reference answers may **synthesize** across chunks.

## Why this pivot happened

Custom **path mining** on the 2024 FinReflectKG slice was structurally useful, but **custom NL question generation** proved unreliable for a primary benchmark. MultiHop already ships **curated** multi-hop Q/A plus **evidence chunks**.

## Important interpretation

MultiHop is a **multi-hop financial reasoning / evidence** benchmark, not pure extractive QA. **Primary metrics** should target **gold evidence unit recovery**; **answer-level** grading is **secondary** and mostly **manual / small-n**.

## Built artifacts (do not delete)

**MultiHop / eval prep (under `artifacts/` or `data/raw/`, gitignored):**

- `data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json`
- `artifacts/eval/multihopqa_eval_subset.json` (50-question balanced subset)
- `artifacts/eval/multihopqa_evidence_eval_subset.json` + `multihopqa_evidence_eval_subset_review.csv`
- `artifacts/reports/multihopqa_reference_inspection.{json,md}`
- `artifacts/reports/multihopqa_evidence_eval_prep.{json,md}`

**2024 FinReflectKG slice (supporting; gitignored `data/processed/`):**

- `triples_2024.parquet`, `chunks_2024.parquet`, `edges_2024.parquet`, `nodes_2024.parquet`
- `candidate_paths_2hop.parquet`, `candidate_paths_3hop_sample.parquet`, `question_candidate_paths_2024.parquet`

**Scripts:** `scripts/import_inspect_multihopqa_benchmark.py`, `scripts/prepare_multihopqa_evidence_subset.py`, `scripts/generate_pilot_questions_2024.py` (slice-local pilot only; **not** primary benchmark).

## Primary vs supporting

| Primary | Supporting / extension |
|--------|-------------------------|
| FinReflectKG-MultiHop QA + gold chunks | 2024 all-company slice + mined candidate paths |
| Evidence retrieval metrics | Optional slice-local pilots, KG ID alignment experiments |

## What not to touch without explicit intent

- Do **not** delete **imported MultiHop JSON**, the **50-question** subset, or the **evidence-eval** subset JSON.
- Do **not** delete **2024 slice / candidate path** parquets.
- Do **not** revert the benchmark pivot to **custom QA generation as primary**.
- Do **not** reintroduce the **old heuristic SEC graph** or **13-question** set as the main eval.

## Current non-goals

Retrieval implementation, vector indexes, automated answer generation at scale, full benchmark **answer** evaluation runs, live news, stock prediction, GNN training, graph-denoising-as-main-experiment, production cloud deployment—unless the charter is explicitly revised.

## Next immediate task

**Manually spot-check** `artifacts/eval/multihopqa_evidence_eval_subset.json` (and the review CSV): confirm gold units align with questions, note any items for `manual_keep` / `manual_evidence_sufficient`.

## Future task order

1. Prepare / verify evidence subset (**done** by `prepare_multihopqa_evidence_subset.py`; optional **human review** of gold units).
2. **Retrieval design** captured in `docs/RETRIEVAL_EXPERIMENT_DESIGN.md` (corpus Option B; oracle vs hybrid rules).
3. Build **MultiHop corpus** parquet from all 555 questions (`chunks_full555`).
4. Flatten **evidence-eval subset** to eval tables for batch runs.
5. Implement **text-only lexical** baseline (BM25/TF-IDF).
6. Implement **KG-linked oracle** evidence baseline (same output schema).
7. Implement **hybrid** query expansion + same corpus/ranker.
8. Implement **evidence metrics** and comparison report.
9. Optional: **qualitative** answer generation on a **small manual** subset only.

## Git hygiene

Project `.gitignore` covers `data/raw/`, `data/processed/`, `artifacts/reports/`, `artifacts/eval/`. **Commit** source (`scripts/`, `docs/`, `PROJECT_CHARTER.md`, `.gitignore`) when ready; **do not commit** large generated JSON/parquet.
