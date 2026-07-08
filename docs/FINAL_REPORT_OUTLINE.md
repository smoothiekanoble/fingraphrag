# Final project report outline (Graph ML / GraphRAG term project)

**Purpose:** Outline and narrative scaffolding for the write-up. Source facts below align with committed scripts and generated reports (re-run scripts to refresh numbers if inputs change).

> **2026-07-07 result update:** Supersedes older outline bullets saying the hybrid underperformed. Current scripts compare a strengthened text-only unigram+bigram TF-IDF baseline against a corrected graph-seeded hybrid reranker. At k=20, text-only recall is **0.820**, hybrid graph-seeded recall is **0.967**, and oracle recall is **1.000**. Hybrid minus text-only recall@20 is **+0.147** with paired bootstrap 95% CI **[0.090, 0.207]**; all-gold recovery improves from **0.60** to **0.92**.

> **2026-07-08 generation update:** Controlled GPT-4o-mini generation over the 50-question subset compares closed-book, text-only RAG, graph-seeded GraphRAG-style RAG, and oracle RAG with the same prompt, k=5, 900-token context budget, temperature 0.0, and max 80 generated tokens. GraphRAG improves generated number recall from **0.1688** to **0.2745** over text-only RAG (**62.7% relative lift**); paired delta **+0.1058**, bootstrap 95% CI **[0.0337, 0.1879]**. Generated token F1 improves from **0.1047** to **0.1581**; paired delta **+0.0534**, 95% CI **[0.0165, 0.0945]**.

**Branch / checkpoint:** `multihopqa-primary-benchmark`; retrieval pipeline and summarizer committed through `694c9c1` (*analysis: summarize evidence retrieval results*).

**Resume-safe bullet:** Built a GraphRAG-style financial QA system that improved generated number recall by **62.7%** over conventional RAG using the same **GPT-4o-mini** generator.

---

## 1. Title

**Evaluating KG-Linked Evidence Retrieval for Multi-Hop Financial QA over SEC 10-K Disclosures**

*(Alternative subtitles: “A FinReflectKG-MultiHop Case Study”; “Text, Oracle, and Graph-Seeded Lexical Baselines.”)*

---

## 2. Abstract (draft)

Multi-hop financial question answering often requires evidence scattered across long SEC filings and multiple relational hops. We study **evidence retrieval**—recovering the benchmark’s gold supporting chunks—not strict exact-match scoring of reference answers, which may **synthesize** prose across passages. Using the public **FinReflectKG-MultiHop** benchmark, we compare three systems on a shared **full-555 deduplicated chunk corpus** (~826 unique chunks) and a **50-question** evidence evaluation subset: **(1)** **text-only** TF–IDF retrieval from questions alone; **(2)** a **KG-linked oracle** that returns benchmark gold path evidence (upper bound, not deployable); **(3)** **hybrid graph-seeded lexical reranking** that uses entities, entity types, naturalized pattern labels, and non-oracle entity/ticker compatibility—without gold chunk IDs, page IDs, source-file labels, answers, or gold chunk text. At **k = 20**, the hybrid improves recall from **0.820** to **0.967** versus text-only, while the oracle achieves **perfect** mean recall, hop coverage, and all-gold recovery with roughly **10× fewer** mean estimated retrieved tokens than top-20 retrieval. **Conclusion:** graph/path information can outperform conventional text-only retrieval when it guides ranking; correct KG-linked evidence remains the context-efficiency ceiling.

Controlled end-to-end generation with **GPT-4o-mini** adds a secondary answer-grounding result: at **k = 5**, graph-seeded RAG improves generated number recall from **0.1688** to **0.2745** versus text-only RAG (**62.7% relative lift**) on the same 50 questions. This is evidence-backed but benchmark-scoped; avoid claiming production QA accuracy, full graph traversal, or full SEC-corpus search.

---

## 3. Introduction

- **Setting:** SEC Form **10-K** disclosures are long, multi-entity, and evidence-dense; answers to financial analyst-style questions often depend on **multiple** passages and **relational** structure (segments, ownership, regulation, metrics).
- **Challenge:** **Text-only** retrieval can surface relevant wording yet still **miss** multi-hop support or conflate entities when the corpus is broad; **knowledge graphs** encode entities, types, and relation paths that mirror the reasoning chain.
- **Motivation:** **GraphRAG** and KG-guided retrieval aim to combine structured signals with passage retrieval; it is unclear how much naive “graph seeding” helps versus ceiling conditions that assume a correct path.
- **Research question (from design doc):** Under a **shared chunk corpus** and **shared gold evidence keys**, does **KG-linked / graph-seeded** evidence retrieval recover gold supporting evidence **more efficiently** than **text-only** retrieval for multi-hop financial QA—and how does a simple hybrid expansion behave relative to both?

---

## 4. Related work

- **FinReflectKG:** Large SEC-aligned financial KG (upstream licensing **CC-BY-NC-4.0** per project charter); provides structured entities and relations aligned to filings.
- **FinReflectKG-MultiHop:** Public multi-hop QA release with **natural questions**, **reference answers**, and **gold hop-level chunks** in `path_data` (no triplet/edge IDs in the QA JSON—linking to KG row IDs is optional future work).
- **GraphRAG / KG-guided RAG:** Systems that use graphs to retrieve, route, or ground text; this project isolates **evidence chunk recovery** rather than end-to-end generation quality.
- **Why evidence retrieval:** MultiHop answers may **synthesize**; **exact answer match** is a weak primary signal. **Primary metrics** target **gold chunk keys**, **hop coverage**, and **context size** (e.g., estimated tokens in top-k).

---

## 5. Data / benchmark

| Item | Detail |
|------|--------|
| **Release** | FinReflectKG-MultiHop `final_master_dataset.json` (**555** questions; **290** two-hop / **265** three-hop in full release). |
| **Eval subset** | **50** questions (**25** two-hop / **25** three-hop), balanced by `document_relationship` and pattern diversity (`prepare_multihopqa_evidence_subset.py`). |
| **`document_relationship` (n=50)** | **intra_document:** 24; **inter_document_same_company:** 21; **inter_document_cross_company:** 5. |
| **Retrieval corpus (Option B)** | All unique hop chunks from the **full 555** release, deduped by `source_file::page_id::chunk_id` → **826** rows (`build_multihopqa_retrieval_corpus.py`). |
| **Gold units (subset)** | **125** hop-level gold evidence rows; **114** distinct `gold_source_page_chunk_keys` (`multihopqa_corpus_build_report.json` / prep reports). |
| **Answers** | **Synthesis allowed**; **evidence retrieval** is the primary evaluation focus. |

**Artifact pointers:** [`artifacts/reports/multihopqa_reference_inspection.md`](../artifacts/reports/multihopqa_reference_inspection.md), [`artifacts/reports/multihopqa_evidence_eval_prep.md`](../artifacts/reports/multihopqa_evidence_eval_prep.md), [`artifacts/reports/multihopqa_corpus_build_report.md`](../artifacts/reports/multihopqa_corpus_build_report.md).

---

## 6. Methods

### System 1: Text-only TF-IDF

- **Query:** Question string only.
- **Corpus:** `chunks_full555.parquet` (826 chunks).
- **Ranker:** scikit-learn `TfidfVectorizer` (English stop words, word unigrams, `max_df=0.95`, `min_df=1`) + cosine similarity; top **20** reported.
- **Leakage:** No entities, pattern, path_data, gold keys, or answers in the query.

### System 2: KG-linked oracle (gold path evidence)

- **“Retrieval”:** Returns benchmark **gold_evidence_units** for each question (deduped by `source_page_chunk_key`, deterministic hop order)—**oracle / upper bound**, not a learned retriever.
- **Purpose:** Metric sanity check, **ceiling** on recall/hop coverage, **context-size reference** (minimal mean tokens when k ≥ unique gold count per question).

### System 3: Hybrid graph-seeded lexical

- **Query/reranking:** Weighted string: question **x3**, entities **x2**, naturalized **pattern** **x2**, naturalized **entity_types** **x1**; same TF-IDF family as System 1 plus non-oracle entity/ticker compatibility reranking.
- **Leakage rules:** No gold keys, page IDs, gold source files, gold chunk text, path_data chunk text, or answers in the query/reranker (per `RETRIEVAL_EXPERIMENT_DESIGN.md`).

### Metrics (k ∈ {3, 5, 10, 20})

- **Recall@k**, **precision@k** (relevant / k for text-only and hybrid; oracle precision uses actual retrieved count in its implementation—cite both definitions if needed).
- **Reciprocal rank** of first gold hit in top-k.
- **Hop coverage@k** (fraction of hop-level gold keys covered in top-k, using `evidence_eval_gold_units.parquet` order).
- **All-gold recovered@k** (binary rate: all gold keys ⊆ top-k).
- **Source-file / page recall@k** (gold filing or page hit rate in top-k).
- **Approx retrieved context tokens@k** (sum of `approx_token_count` over top-k corpus rows).

**Design reference:** [`docs/RETRIEVAL_EXPERIMENT_DESIGN.md`](RETRIEVAL_EXPERIMENT_DESIGN.md).

---

## 7. Results

### Main table (aggregate means, **k = 20**)

| System | Mean recall@20 | Mean hop cov@20 | All-gold rate@20 | Mean approx tokens@20 |
|--------|----------------|-----------------|------------------|------------------------|
| **Text-only TF-IDF** | **0.820** | **0.823** | **0.60** | **6805.5** |
| **KG-linked oracle** | **1.000** | **1.000** | **1.00** | **678.3** |
| **Hybrid graph-seeded** | **0.967** | **0.967** | **0.92** | **7043.5** |

*(Full k-grid and CSV tidy format: [`artifacts/results/evidence_retrieval_comparison.csv`](../artifacts/results/evidence_retrieval_comparison.csv).)*

### Interpretation

- **Text-only** is **strong** on this **benchmark-aligned** corpus: lexical overlap between questions and chunk text already yields **0.820** mean recall@20.
- **Oracle** shows **perfect** mean evidence metrics and **compact** context: at k=20, mean estimated retrieved tokens are roughly **9.5× smaller** than text-only while holding recall at **1.0**—a **ceiling** and **efficiency** reference, not a deployable system.
- **Hybrid** graph-seeded reranking improves mean recall by **+0.147**, hop coverage by **+0.143**, and all-gold recovery by **+0.320** at k=20 versus text-only.
- **Answerability extension:** at k=20, graph-seeded RAG improves answer-number recall in retrieved context from **0.864** to **0.907** and entity recall from **0.690** to **0.765**. Bootstrap CIs for hybrid-minus-text are positive for both number recall (**[0.018, 0.073]**) and entity recall (**[0.040, 0.115]**).
- **GPT-2-family sanity:** `distilgpt2` generation on a small subset remains weak for both systems, so the strong claim should be retrieval/answerability superiority, not tiny-GPT-2 synthesis quality.
- **Small instruction-model sanity:** `Qwen/Qwen2.5-0.5B-Instruct` on a six-question subset improves generated token F1 from **0.053** to **0.103** and generated number recall from **0.075** to **0.298** when given graph-seeded context instead of text-only context. Treat this as supporting, small-n evidence.

**Artifact pointers:** per-system [`artifacts/reports/text_only_retrieval_report.md`](../artifacts/reports/text_only_retrieval_report.md), [`artifacts/reports/kg_linked_oracle_retrieval_report.md`](../artifacts/reports/kg_linked_oracle_retrieval_report.md), [`artifacts/reports/hybrid_graph_seeded_retrieval_report.md`](../artifacts/reports/hybrid_graph_seeded_retrieval_report.md); combined [`artifacts/reports/evidence_retrieval_comparison.md`](../artifacts/reports/evidence_retrieval_comparison.md).

---

## 8. Discussion

- **Graph evidence** is **highly valuable** when it **selects the right path** (oracle)—both **coverage** and **token efficiency** vs scrolling 20 chunks of mixed filings.
- **Naive** concatenation of **entities** and **pattern** phrases into a lexical query is **not sufficient** to beat **question-only** retrieval here; expansion can **skew** term weights.
- **GraphRAG** upside likely depends on **retrieval design** (traversal, constraints, linking, reranking)—not only on exposing structured labels as bag-of-words.
- **Corpus scope:** **826** chunks is **small** and **aligned** with the benchmark release; results **do not** characterize open-domain retrieval over all SEC filings.

---

## 9. Limitations

- **Oracle** is **not deployable**; it uses **gold path** evidence from the benchmark.
- **Corpus** is **826** unique MultiHop chunks, **not** the full SEC universe or full FinReflectKG chunk table.
- **Hybrid** is **lexical expansion**, not **graph traversal** or learned entity linking to KG triple IDs.
- **No dense retrieval**, **cross-encoder reranking**, or **LLM answer generation** in the reported numbers.
- **MultiHop answers** may **synthesize**; **exact answer grading** was **not** primary.
- **License:** FinReflectKG-MultiHop repo **license file not specified** on GitHub at last charter check; treat reuse terms as **unspecified** until a LICENSE appears (**PROJECT_CHARTER.md**).

---

## 10. Future work

- **Scale corpus:** e.g., larger **FinReflectKG / SEC** chunk pool (stress test vs **~132k**-chunk 2024-style slice mentioned in project notes—ingestion and alignment work).
- **True graph traversal** from **query entities** (not only string expansion).
- **Entity linking** to FinReflectKG **triplet / node IDs** where available.
- **Dense retrieval** (e.g., bi-encoders) and **reranking**.
- **Answer generation** with **explicit citations** to retrieved chunks; small **manual** answer review.
- **Compare** against **full 2024 all-company** slice workflows for coverage and noise—**secondary** to MultiHop primary benchmark per charter.

---

## 11. Conclusion

On FinReflectKG-MultiHop with a **shared 826-chunk** corpus and **50-question** evidence subset, **text-only TF-IDF** already achieves strong **gold chunk recovery**, while a **graph-seeded hybrid reranker** substantially improves evidence recovery over text-only. A **KG-linked oracle** marks a **tight, perfect-evidence ceiling** with **far less** context, suggesting that future GraphRAG work should move from graph-seeded reranking toward true traversal or learned graph-aware retrieval.

---

## Suggested figures / tables (final report or slides)

| # | Content | Primary artifact |
|---|---------|------------------|
| F1 | MultiHop scale: 555 Q, hop/doc-rel distributions | `multihopqa_reference_inspection.md` |
| F2 | Eval subset design: 50 Q, balance, risk flags | `multihopqa_evidence_eval_prep.md` |
| F3 | Corpus build: 826 chunks, dedup stats | `multihopqa_corpus_build_report.md` |
| T1 | Main metrics grid (k ∈ {3,5,10,20}) all systems | `evidence_retrieval_comparison.md` / `.csv` |
| T2 | k=20 headline row + token efficiency ratios | `evidence_retrieval_comparison.json` (`context_efficiency_at_k20`) |
| T3 | Optional: breakdown by `hop_count` / `document_relationship` @20 | Each `*_retrieval_report.json` → `breakdown_*` |
| F4 | Pipeline diagram: data → three systems → metrics | Draw from `RETRIEVAL_EXPERIMENT_DESIGN.md` |

---

## Reproducibility checklist (run from repo root)

**Prerequisites:** Python env with `pandas`, `pyarrow`, `scikit-learn`, `numpy`; gitignored `data/raw/.../final_master_dataset.json` and `artifacts/eval/multihopqa_evidence_eval_subset.json` present (from prior prep).

1. `python scripts/import_inspect_multihopqa_benchmark.py` — inspect / validate MultiHop import.
2. `python scripts/prepare_multihopqa_evidence_subset.py` — build 50-Q evidence eval JSON (+ review CSV).
3. `python scripts/build_multihopqa_retrieval_corpus.py` — `chunks_full555.parquet`, eval parquets, corpus build report.
4. `python scripts/run_text_only_retrieval.py` — text-only results + report.
5. `python scripts/run_kg_linked_oracle_retrieval.py` — oracle results + report.
6. `python scripts/run_hybrid_graph_seeded_retrieval.py` — hybrid results + report.
7. `python scripts/summarize_retrieval_results.py` — `evidence_retrieval_comparison.{csv,json,md}`.
8. `python scripts/run_rag_answerability_eval.py` — answerability metrics over retrieved contexts.
9. Optional: `python scripts/run_rag_answerability_eval.py --generate --model-name distilgpt2 --model-kind causal --generation-limit 6 --generation-k 5` — GPT-2-family generation sanity check.
10. Optional: `python scripts/run_rag_answerability_eval.py --generate --model-name Qwen/Qwen2.5-0.5B-Instruct --model-kind causal --generation-limit 6 --generation-k 5 --max-input-tokens 1800 --max-new-tokens 96` — small open instruction-model generation sanity check.

**Committed references:** `PROJECT_CHARTER.md`, `docs/CURRENT_PROJECT_STATE.md`, `docs/RETRIEVAL_EXPERIMENT_DESIGN.md`, scripts under `scripts/`.

---

## Document control

- **Created for:** CSCE 689 Graph ML / GraphRAG-style term project write-up.
- **Does not replace:** running experiments; numbers above match the summarized reports at generation time—re-run step 7 after any retrieval re-execution.
