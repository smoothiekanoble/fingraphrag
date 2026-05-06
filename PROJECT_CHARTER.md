# Project Charter

**Status:** Source of truth for all future work on this repository.  
**Scope:** Multi-hop, entity-centric financial evidence tracing using an SEC-aligned knowledge graph and 10-K text.  
**Last updated:** 2026-05-05

### Benchmark source and evaluation philosophy

1. **Primary benchmark source:** the public **FinReflectKG-MultiHop** QA dataset ([`finreflectkg/finreflectkg-multihopqa`](https://github.com/finreflectkg/finreflectkg-multihopqa)), imported under `data/raw/` (gitignored). It provides curated multi-hop questions and **gold evidence chunks** in `path_data` (`chunk_text`, `source_file`, `page_id`, `chunk_id`). The repo’s own license file is not specified on GitHub; treat reuse terms as **unspecified** unless a LICENSE appears; upstream **domyn/FinReflectKG** remains **CC-BY-NC-4.0** separately.

2. **Primary evaluation target:** **evidence retrieval / evidence tracing**—whether systems recover the **gold supporting chunks** (and, where applicable, graph-linked path evidence) efficiently and faithfully. This is **not** framed as strict **extractive exact-match** QA on final answers.

3. **Interpretation of MultiHop:** answers may **synthesize** across chunks; **exact string match on the reference answer is secondary**. **Primary metrics** should stress **gold evidence recovery** (and related traceability), with answer-level scoring reserved for **qualitative / small manual** review unless the charter is amended.

4. **Systems to compare later (same tasks, different retrieval):**
   - **Text-only retrieval** over filing chunks.
   - **KG-linked / path-based evidence** retrieval (graph structure and hops as the evidence channel).
   - **Hybrid graph-seeded text retrieval** (graph constrains or seeds chunk retrieval).

5. **Supporting artifact (not the primary QA benchmark):** the custom **2024 all-company FinReflectKG slice** (`data/processed/finreflectkg_2024/*.parquet`) and mined candidate paths remain for **extension, alignment checks, and tooling**—**do not delete** these artifacts.

6. **Strict non-goals (primary program):** old **heuristic SEC graph** as main KG; legacy **13-question** eval set; **graph denoising** as the main experiment; **GNN training**; **stock prediction**; **live news** ingestion; **production app / cloud deployment** as a deliverable.

---

## 1. Project objective

Build a reproducible benchmark and pipeline for **multi-hop, entity-centric financial evidence tracing** using the **FinReflectKG-MultiHop** benchmark as the primary question-and-gold-evidence source. Compare how well **text-only chunk retrieval**, **KG-linked path evidence**, and **hybrid graph-seeded retrieval** **recover gold evidence** (and support faithful citations)—with **answer generation quality** as a **secondary**, mostly manual or small-sample concern.

Success is **first** measured by **evidence recovery and traceability** to the right filing passages (and graph context where used), not by trading returns, news timeliness, or single-hop lookup alone.

---

## 2. Correct data sources


| Layer             | Source                                                                                                                                                  | Role                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **Primary graph** | **FinReflectKG** or an **equivalent SEC-derived financial KG** (same design intent: structured entities, relations, and temporal alignment to filings). | Ground-truth structure for entities, relations, and multi-hop paths; retrieval and/or grounding for hybrid systems. |
| **Text**          | **SEC Form 10-K** filings, **aligned to graph entities and fiscal years** (same CIK/ticker/entity identifiers and reporting periods as the KG).         | Chunked corpus for RAG and for attaching natural-language evidence to graph-aligned answers.                        |


**Alignment requirement:** Graph nodes/edges and text chunks must share a consistent **entity ID** and **year/period** scheme so that hybrid retrieval can join graph evidence to filing text without ad hoc merging of unrelated graphs.

**Out of scope for default data:** live or dynamic news feeds, alternative KGs used only for “graph source comparison,” and hand-built heuristic SEC graphs as the main knowledge source.

---

## 3. Systems compared

Three conditions define the core experimental comparison (evidence-focused):

1. **Text-only retrieval**
  Retrieve **10-K chunks** only (dense/sparse or other corpus search). Graph is not used at retrieval time.
2. **KG-linked / path evidence retrieval**
  Use **FinReflectKG** (or equivalent) **structure and hops** as the primary evidence channel (path-, triple-, or subgraph-centric retrieval). Filing text may be referenced only to the extent encoded on graph edges/nodes, per experiment protocol.
3. **Hybrid graph-seeded retrieval**
  **Joint** use of **graph paths/entities** to **seed or constrain** **filing-chunk retrieval** (e.g., path-guided expansion, entity-linked chunk retrieval).

All three share the **same MultiHop-derived (or derivative) question split** and **the same gold evidence units** for scoring retrieval; any LLM use for verbalization should be **held comparable** across arms so differences attribute to **retrieval modality**, not ad hoc decoding changes.

---

## 4. Evaluation task design

- **Task type:** Multi-hop **financial reasoning with evidence**, using MultiHop’s **natural questions** and **chunk-aligned path_data**. Entity and time context matter; questions may require **cross-chunk synthesis** in the reference answers.
- **Question origin:** **Primary:** **FinReflectKG-MultiHop** (`final_master_dataset.json`). **Secondary / extension:** slice-local artifacts from the **2024 FinReflectKG** slice—not legacy fixed question sets from earlier prototypes.
- **Gold for retrieval:** **Gold evidence units** = hop-level `source_file`, `page_id`, `chunk_id`, `chunk_text` (see `scripts/prepare_multihopqa_evidence_subset.py`). There are **no** `triplet_id` / `edge_id` / `chunk_key` fields in the MultiHop release; linking to row-level KG IDs is **out of band** and optional.
- **Metrics (directional):** **Primary:** evidence retrieval quality (e.g., recall/precision of gold chunks, rank of gold units, traceability). **Secondary:** answer-level agreement or LLM-judge scores on a **small manual subset** only—**not** the main headline metric while answers remain synthesizing.

The old **13-question** benchmark is **not** the evaluation backbone for this redesign.

---

## 5. Deprecated prototype assumptions to avoid

Future work must **not** treat the following as the default design:


| Deprecated item                                        | Why avoid it                                                                                                       |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| **Heuristic SEC graph** as the main graph              | Not the agreed primary graph; undermines comparability to FinReflectKG-style work.                                 |
| **Legacy 13-question set**                             | Superseded by FinReflectKG / MultiHop-style evaluation design.                                                     |
| **Graph-source comparison** as the **main** experiment | Primary comparison is **retrieval architecture** (text vs graph vs hybrid), not competing graph databases/sources. |
| **Graph denoising ablation** (prototype)               | Out of current charter unless explicitly reopened.                                                                 |
| **Merged-graph approach** by default                   | No default fusion of multiple graphs; use a **single** FinReflectKG-class KG unless the charter is amended.        |
| **Dynamic news ingestion**                             | Out of scope; breaks alignment and reproducibility assumptions for this project.                                   |
| **Stock prediction**                                   | Non-goal; not the task.                                                                                            |
| **GNNs**                                               | Not in scope **unless** the charter is explicitly revised to reopen them.                                          |
| **Production app / cloud deployment**                    | Not a project deliverable unless explicitly reopened.                                                              |


If an older document or branch references the above as central, treat it as **historical prototype scaffolding**, not as requirements for new implementation.

---

## 6. Implementation phases

Phases are **sequential priorities**; later phases depend on stable contracts from earlier ones.


| Phase                       | Focus                                                                                                         | Deliverables (conceptual)                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **0 – Charter & contracts** | Freeze scope, IDs, and folder conventions.                                                                    | This charter; entity/year ID conventions documented in repo.                             |
| **1 – Data & alignment**    | Obtain or build access to FinReflectKG (or equivalent); ingest and chunk 10-Ks with **entity+year** metadata. | Repeatable download/parse/chunk pipeline; manifest linking chunks to KG keys.            |
| **2 – Task & labels**       | Freeze **MultiHop**-derived evidence-eval splits; optional slice extensions.                                  | Evidence-eval JSON/CSV; manual review flags.                                             |
| **3 – Baselines**           | Implement **text-only**, **KG-path**, and **hybrid graph-seeded** retrieval behind a common API.                | Three runnable configs; comparable decoding if an LLM is used.                           |
| **4 – Evaluation**          | Run retrieval metrics on gold chunks/paths; small-sample answer QA if needed.                                 | Results tables; failure modes (missing chunk, wrong filing, wrong hop).                  |
| **5 – Write-up**            | Reproducibility bundle (versions, seeds, commands).                                                           | README or paper-style appendix listing how to reproduce main numbers.                    |


**Code:** No implementation is mandated by this charter document alone; implementation begins in Phase 1+ according to team priorities.

---

## 7. Rules for future agents

1. **This file is authoritative** for scope, data sources, systems under comparison, and non-goals. If another document disagrees, **update the other document** or flag the conflict—do not silently follow stale specs.
2. **Do not reintroduce** the heuristic SEC graph, the old 13-question set, merged-graph-by-default, graph-source-as-main-experiment, news ingestion, stock prediction, or GNNs **without an explicit user decision** to amend the charter.
3. **Preserve alignment** between KG and 10-K processing; new scripts should not fork entity/year semantics without updating shared conventions.
4. **Keep the three-system comparison** (text / graph / hybrid) as the **core** experimental axis unless the user changes the charter.
5. **Prefer small, reviewable changes** tied to a single phase; avoid drive-by refactors unrelated to the active phase.
6. **Document assumptions** that are not yet in the charter in a short note or PR description, and **promote** recurring assumptions into this file after user confirmation.
7. **Evaluation questions** must follow FinReflectKG / MultiHop-style design principles; do not resurrect deprecated question sets as the primary benchmark.

---

## Explicit non-goals (summary)

- No heuristic SEC graph as the **main** graph.  
- No old **13-question** set as the primary evaluation.  
- No **graph-source comparison** as the main experiment.  
- No **graph denoising** as the main experiment.  
- No **dynamic news** ingestion.  
- No **stock prediction**.  
- No **GNNs** unless the charter is reopened.  
- No **merged graph** by default.  
- No **production app / cloud deployment** as a default deliverable.

---

*Amendments: Any material change to objectives, primary graph, text source, compared systems, or non-goals should be recorded here with a short rationale and date.*



## Scope refinement: raw KG vs active corpus vs evaluation size

This project distinguishes between three different notions of scope:

1. **Raw source**

   - The raw source is the full public `domyn/FinReflectKG` dataset.

   - The full dataset is treated as the upstream source of truth, but the first implementation does not perform all-year indexing or all-year graph traversal.

2. **Main active experiment corpus**

   - The main experiment corpus is the complete 2024 filing-grounded slice of FinReflectKG.

   - The slice is defined by source filing metadata: `year == 2024`.

   - The slice is not defined by manually selecting a small company list.

   - All entities and targets appearing in 2024 filing-derived rows remain valid graph nodes, including external companies, products, risks, segments, regulators, geographies, financial metrics, and other non-filer entities.

3. **Evaluation benchmark**

   - The **primary** evaluation benchmark is the **FinReflectKG-MultiHop** release (555 items; 2- and 3-hop; gold chunks in `path_data`).

   - **Evidence-eval subsets** (e.g. `artifacts/eval/multihopqa_evidence_eval_subset.json`) are **gitignored** working artifacts for retrieval experiments—not a replacement for retaining the **full** imported `final_master_dataset.json`.

   - The **2024 slice** supports alignment and hybrid experiments but is **not** the primary QA benchmark source.

The first implementation should build and inspect the 2024 slice before introducing any smaller company subset. A company-count subset should only be introduced if dataset inspection shows that the all-company 2024 slice is too large for local processing.

Out of scope for the first implementation:

- full all-year graph traversal

- global 2-hop/3-hop path enumeration

- full all-year vector indexing

- dynamic/news ingestion

- stock prediction

- GNN training

- using the old heuristic SEC graph as the main graph

---

## Optional: slice-local pilot packets (not primary benchmark)

For **2024-slice-only** experiments, `scripts/generate_pilot_questions_2024.py` can still emit prompt packets / validated pilots under `artifacts/eval/`; that workflow is **supplementary** to the MultiHop primary benchmark above.