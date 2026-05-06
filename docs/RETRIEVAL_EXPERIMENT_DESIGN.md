# Retrieval Experiment Design

Design-only document: **no retrieval code, corpus parquet, or evaluation runs** are implied by this file alone. Implementation should follow `PROJECT_CHARTER.md` and `docs/CURRENT_PROJECT_STATE.md`.

---

## Current benchmark source

- **Primary benchmark:** the released **FinReflectKG-MultiHop** QA dataset ([`finreflectkg/finreflectkg-multihopqa`](https://github.com/finreflectkg/finreflectkg-multihopqa)), imported as `data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json` (gitignored).
- **Evidence-eval subset:** `artifacts/eval/multihopqa_evidence_eval_subset.json` (produced by `scripts/prepare_multihopqa_evidence_subset.py`; gitignored). Each item lists **gold evidence units** (per-hop rows from `path_data`) plus `gold_source_page_chunk_keys`.
- **Reference answers** may **synthesize** across chunks; **primary evaluation** is **evidence retrieval** (recovery of gold chunk keys / content), **not** exact string match on the benchmark answer text.

---

## Main research question

**Does KG-linked / graph-seeded retrieval recover gold supporting evidence more efficiently than text-only retrieval for multi-hop financial QA—under a shared chunk corpus and shared gold keys?**

“Efficiently” is operationalized via retrieval depth (k), context size (chunk count / estimated tokens), and evidence-centric metrics below—not via trading or financial performance.

---

## Retrieval corpus design

Four corpus options, compared for scope and engineering cost:

| Option | Description | Assessment |
|--------|-------------|------------|
| **A** | Only gold chunks from the **50-question** evidence-eval subset. | **Too easy** for main results; useful for **pipeline debugging** and metric sanity checks only. **Not recommended** as the default eval corpus. |
| **B** | **All unique** chunk instances appearing anywhere in the **full 555-question** `final_master_dataset.json`, deduplicated by `source_file::page_id::chunk_id` (same key as `source_page_chunk_key` without filename quirks). | **Recommended default** for v1: benchmark-aligned, includes **gold plus in-release distractors**, bounded size (~157 unique `source_file` names in the release; unique triples of file/page/chunk smaller than “all FinReflectKG”). |
| **C** | All chunks from **domyn/FinReflectKG** whose `source_file` appears in MultiHop filenames. | **Stronger** alignment to KG row IDs and chunk keys later; **more ingestion/join work**. **Optional extension** after Option B works. |
| **D** | Full FinReflectKG **all-years** chunk corpus. | **Too heavy** and misaligned with “first implementation”; **not** the default. |

**Default recommendation:** **Option B** — build a single deduplicated chunk table from **all 555** questions’ `path_data` hop objects (`chunk_text`, `source_file`, `page_id`, `chunk_id`), keyed by **`source_page_chunk_key` = `source_file::page_id::chunk_id`**. Text-only and hybrid both retrieve rows from this table; metrics compare returned keys to per-question `gold_source_page_chunk_keys`.

---

## Gold evidence definition

For each benchmark question (and each row in the evidence-eval subset), **gold evidence** is the set of hop-level units from `path_data`:

| Field | Role |
|--------|------|
| `source_file` | Filing PDF name as in MultiHop (e.g. `CSCO_10k_2024.pdf`). |
| `page_id` | e.g. `page_76`. |
| `chunk_id` | e.g. `chunk_4`. |
| `chunk_text` | Raw chunk body (stored in corpus for retrieval). |
| `source_page_chunk_key` | **`source_file::page_id::chunk_id`** — canonical join key for metrics. |

**Metrics** compare the ordered or unordered set of **retrieved** `source_page_chunk_key` values (from the retriever’s top-k) against **`gold_source_page_chunk_keys`** from the eval JSON. Optional breakdowns: `source_file`-level recall, `page_id`-level recall, hop-index coverage if hop metadata is carried in corpus rows.

---

## System 1: Text-only retrieval

| Aspect | Definition |
|--------|------------|
| **Input** | **Question text only** (natural language string from the benchmark). No entity list, no pattern string, no path_data at query time. |
| **Corpus** | **Option B** (full-555 deduplicated chunk table). |
| **Method (v1)** | **Lexical** retrieval first: **BM25** or **TF-IDF** over a preprocessed text field (e.g. `chunk_text` + optional light metadata not leaking gold IDs). |
| **Output** | Top-**k** chunks with at least `source_file`, `page_id`, `chunk_id`, `source_page_chunk_key`, and snippet or full `chunk_text` for logging. |
| **Constraint** | **No** KG structure, **no** path_data, **no** oracle access to gold keys at query time. |

---

## System 2: KG-linked / path evidence baseline

| Aspect | Definition |
|--------|------------|
| **Role** | **Oracle / upper-bound** “KG-linked evidence” condition: shows how the task behaves when **gold path evidence is already supplied**—not a realistic learned retriever. |
| **Input** | Question ID and/or packaged **`gold_evidence_units`** (or equivalent rows) from the benchmark / evidence-eval JSON—i.e. the **labeled** hop chunks for that question. |
| **Output** | Exactly the benchmark-provided units (same keys as gold). |
| **Metrics** | Should show **~100% recall** of `gold_source_page_chunk_keys`, **minimal** extra context (only gold units), and **tight** token counts—used to validate metric code and sanity-check hybrid vs ceiling. |

**Important:** In write-ups, label this arm explicitly as **oracle / upper-bound**, not as “the graph retriever.”

---

## System 3: Hybrid graph-seeded text retrieval

**Goal:** Realistic condition that uses **structured benchmark hints** to **seed or expand** a query against the **same Option B corpus** as System 1, **without** leaking gold chunk identities or gold text before retrieval.

### Allowed at query construction time

- Full **question text** (same as text-only).
- **Entities** map (`entities` / `entity_types` from MultiHop).
- **`pattern`** string: relation-type chain; may be **naturalized** into short query phrases (e.g. expand `Has_Stake_In` → “ownership stake”) for lexical retrieval—**no** access to gold hop rows.

### Explicitly disallowed (leakage)

- Using **`gold_source_page_chunk_key`**, **`chunk_id`**, or **`page_id`** from labels to fetch or filter chunks before scoring.
- **Injecting `chunk_text`** from gold hops into the query or into a pre-built pseudo-document that is not part of the global Option B corpus.
- Any shortcut that **selects** gold rows by ID without going through the same ranked retrieval interface as System 1 (for hybrid, the interface is “expanded query → corpus ranker”).

### Distinction vs System 2

| System 2 (oracle) | System 3 (hybrid) |
|-------------------|-------------------|
| Returns **given** gold evidence units. | **Searches** shared corpus with **enriched query** only. |
| Upper bound on evidence metrics. | **Realistic** graph-*seeded* **text** retrieval (structured seeds → lexical or later dense retrieval). |

---

## Metrics

### Primary (evidence retrieval)

All computed against **`gold_source_page_chunk_keys`** for each question, for **k ∈ {3, 5, 10, 20}** (report each k).

Suggested definitions (tunable in implementation):

- **Recall@k:** fraction of gold keys that appear in the top-k retrieved set.
- **Precision@k:** fraction of top-k retrieved keys that are gold.
- **MRR:** reciprocal rank of the **first** retrieved hit that is gold (0 if none in top-k).
- **Hop coverage@k:** if corpus rows carry `hop_index` / hop metadata aligned to gold units, fraction of gold hops with at least one matching key in top-k; else omit or approximate.
- **all_gold_recovered@k:** binary (1 iff recall@k = 1).
- **source_file recall@k:** fraction of distinct gold `source_file` values covered by any retrieved chunk’s file.
- **page recall@k:** same at `(source_file, page_id)` granularity if useful.
- **Context chunk count:** k (or unique k).
- **Estimated context token count:** sum over retrieved `chunk_text` (same tokenizer for all systems).
- **Evidence efficiency:** e.g. **(number of distinct gold keys hit in top-k) / k** or **gold keys hit / estimated tokens**—higher is better when recall is held fixed.

### Secondary (qualitative only)

- **Answer generation quality** on a **small manual subset**—out of scope for primary tables; no requirement for exact-match answer grading as a headline metric.

---

## Fairness / leakage rules

1. **Text-only:** query derived **only** from question text; corpus = Option B; same ranker interface as hybrid where applicable.
2. **Hybrid:** may use **question + entities + entity_types + naturalized pattern**; **must not** use gold `chunk_id`, `page_id`, `source_page_chunk_key`, or gold `chunk_text` as lookup keys or query injection.
3. **KG-linked oracle:** clearly **labeled**; not compared “fairly” as a third retriever but as a **ceiling** on evidence recovery and context size.
4. **Gold keys:** identical `gold_source_page_chunk_keys` per question for all arms; **same** eval split file (`multihopqa_evidence_eval_subset.json`).

---

## Artifact plan (future implementation)

Proposed paths (all under gitignored `data/processed/` or `artifacts/` unless you later promote reports):

| Artifact | Purpose |
|----------|---------|
| `data/processed/multihopqa_corpus/chunks_full555.parquet` | Option B deduplicated chunk corpus + metadata. |
| `data/processed/multihopqa_corpus/evidence_eval_subset.parquet` | Flattened eval rows (question id, gold keys, optional query fields) for batch runs. |
| `artifacts/retrieval/text_only_results.jsonl` | Per-question retrieval traces (text-only). |
| `artifacts/retrieval/kg_linked_oracle_results.jsonl` | Oracle baseline outputs. |
| `artifacts/retrieval/hybrid_results.jsonl` | Hybrid seeded retrieval outputs. |
| `artifacts/results/evidence_retrieval_metrics.csv` | Aggregated metrics by k and system. |
| `artifacts/reports/evidence_retrieval_analysis.md` | Human-readable summary and plots notes. |

When implementing, extend `.gitignore` if needed so `artifacts/retrieval/` and `artifacts/results/` remain local-only (today only `artifacts/eval/` and `artifacts/reports/` are listed).

---

## Implementation order

1. **Build** MultiHop **Option B** corpus artifact from all **555** questions (parse `path_data`, dedupe keys, write `chunks_full555.parquet`).
2. **Convert** evidence-eval subset to flat **eval tables** (join keys, question text, gold key lists).
3. **Implement** text-only **lexical** baseline (BM25/TF-IDF) + top-k export.
4. **Implement** KG-linked **oracle** baseline (read gold units; emit same JSONL schema as text-only for shared metric code).
5. **Implement** **hybrid** query expansion + same ranker/corpus as (3).
6. **Implement** evidence metrics module (shared gold key set operations).
7. **Run** full comparison across k; write `evidence_retrieval_analysis.md`.
8. **Optional:** small manual answer-generation examples only if time remains.

---

## Non-goals

- No **old heuristic SEC graph** as the evaluation KG.
- No **old 13-question** benchmark as primary.
- No **custom QA generation** as the primary benchmark source.
- No **stock prediction**, **GNN training**, **Neo4j**, or **cloud deployment** as deliverables for this track.
- No **exact-match answer grading** as the **primary** success metric.
