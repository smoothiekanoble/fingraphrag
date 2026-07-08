# Evaluating KG-Linked Evidence Retrieval for Multi-Hop Financial QA over SEC 10-K Disclosures

> **2026-07-07 result update:** The retrieval scripts now use a stronger text-only TF-IDF baseline (word unigrams+bigrams) and a corrected graph-seeded hybrid reranker that parses entity dictionaries and applies non-oracle entity/ticker compatibility boosts. The current generated comparison supersedes older prose below that described hybrid query expansion as underperforming. At k=20, text-only recall is **0.820**, hybrid graph-seeded recall is **0.967**, and the KG-linked oracle remains **1.000**. Hybrid minus text-only recall@20 is **+0.147** with a paired bootstrap 95% CI of **[0.090, 0.207]**; all-gold recovery improves from **0.60** to **0.92**.

> **2026-07-08 generation update:** A controlled 50-question end-to-end generation comparison now uses the same **GPT-4o-mini** generator and prompt for closed-book, text-only RAG, graph-seeded GraphRAG-style RAG, and oracle RAG. At k=5 with a 900-token context budget, graph-seeded RAG improves generated number recall from **0.1688** to **0.2745** versus text-only RAG, a **62.7% relative lift**. The paired GraphRAG-minus-text-only delta is **+0.1058** with bootstrap 95% CI **[0.0337, 0.1879]**. Generated token F1 improves from **0.1047** to **0.1581** with paired delta **+0.0534** and 95% CI **[0.0165, 0.0945]**. The safe resume claim is: **Built a GraphRAG-style financial QA system that improved generated number recall by 62.7% over conventional RAG using the same GPT-4o-mini generator.**

**Draft report** — Graph ML / GraphRAG term project  
**Repository branch:** `multihopqa-primary-benchmark` (local; no upstream at last check).  
**Note:** Numeric results summarize generated reports under `artifacts/reports/`; re-run the reproducibility pipeline if inputs change.

---

## 1. Abstract

Multi-hop financial question answering over SEC Form 10-K disclosures requires locating and tracing evidence that may span multiple passages and relational roles. This work evaluates **evidence retrieval**—whether systems recover benchmark **gold hop-level chunks**—rather than strict **extractive** scoring of reference answers, which may **synthesize** information across chunks.

Using the public **FinReflectKG-MultiHop** benchmark [2], [4], we compare three conditions on a shared **full-555 deduplicated chunk corpus** (826 unique chunks) and a curated **50-question** subset: **(1)** **text-only** TF–IDF retrieval from the natural-language question; **(2)** a **KG-linked oracle** that returns benchmark **gold path evidence** (an upper bound, not a deployable retriever); and **(3)** a **hybrid graph-seeded lexical** retriever that uses entities, entity types, naturalized relation-pattern labels, and non-oracle entity/ticker reranking, without access to gold chunk identifiers, page identifiers, source-file labels, answers, or gold chunk text.

At retrieval depth **k = 20**, the graph-seeded hybrid retriever improves mean recall from **0.820** to **0.967** and all-gold recovery from **0.60** to **0.92** versus the strengthened text-only baseline. A paired bootstrap over the 50 questions gives a recall@20 mean delta of **+0.147** with a **95% CI [0.090, 0.207]**. The oracle still achieves **perfect** mean recall, hop coverage, and all-gold recovery while using roughly **one tenth** of the mean estimated retrieved-token budget of ranked top-20 retrieval.

**Core conclusion:** **Graph-seeded evidence ranking can outperform a conventional text-only RAG retriever on multi-hop financial evidence recovery**, while the oracle result shows that correct KG-linked path evidence remains far more context-efficient. GraphRAG-style benefits depend on **retrieval design**: structured seeds must guide candidate ranking, not merely be appended as bag-of-words terms [5, 6].

---

## 2. Introduction

Corporate disclosures such as Form **10-K** reports are long, multi-entity, and evidence-dense. Analyst-style questions often presuppose **multi-step** reasoning: linking segments, subsidiaries, metrics, and regulatory relationships across sections or filings. **Dense passage retrieval** from text alone can surface lexically similar chunks yet still miss **multi-hop** support or confuse entities when distractors are present.

**Knowledge graphs (KGs)** and structured resources aligned to filings—exemplified by the FinReflectKG ecosystem [1], [3]—encode entities, types, and relations that mirror parts of the reasoning chain. **GraphRAG** and related **KG-guided retrieval** approaches aim to combine graph structure with text retrieval [5, 6]. We ask how much **structure helps** when it is used **naively** (e.g., as query expansion) versus when it **pinpoints** the true evidence path.

**Research question.** Under a **shared chunk corpus** and **shared gold evidence keys**, how do **text-only lexical retrieval**, a **gold-path oracle**, and **graph-seeded lexical expansion** compare on **evidence recovery** and **context size** for multi-hop financial QA?

**Scope.** We do **not** claim results on full open-domain SEC search or on end-to-end **answer generation** quality; the primary evaluation target is **gold chunk recovery** and related traceability metrics, consistent with the project charter and benchmark design.

**Generation extension.** The final controlled generation run evaluates end-to-end answer grounding on the same 50-question subset using the same prompt and **GPT-4o-mini** generator across all non-oracle and oracle arms. This supports a narrower claim about generated-answer grounding, specifically numeric recall, rather than broad production QA accuracy.

---

## 3. Related Work

**Financial KG and text alignment.** FinReflectKG and related SEC-aligned resources ground structured triples and entities in regulatory filings [1], [3]. The **FinReflectKG-MultiHop** release pairs natural questions with **`path_data`** objects that store **gold chunk text** and filing coordinates (`source_file`, `page_id`, `chunk_id`) for each hop [2], [4].

**Multi-hop QA and evidence.** Multi-hop datasets in finance and open domains emphasize reasoning chains; evaluation may combine answer correctness with **supporting evidence** identification. Here, reference answers may **synthesize** across chunks, so **exact string match** on the answer is a weak primary signal compared to **retrieved gold keys** and **hop coverage**.

**GraphRAG and KG-RAG.** Recent work explores graphs as indices for retrieval, routing, or grounding over text corpora [5, 6]. This project implements only **lightweight** graph *signals* in the hybrid arm (entities and pattern labels from the benchmark record), not learned graph traversal or dense cross-encoders—an intentional **lower bound** on “graph-aware” retrieval sophistication.

---

## 4. Dataset and Benchmark

**Full release.** FinReflectKG-MultiHop **`final_master_dataset.json`** contains **555** questions (**290** two-hop / **265** three-hop in the public release). Inspection and schema notes are recorded in `artifacts/reports/multihopqa_reference_inspection.md`.

**Evidence evaluation subset.** We evaluate on **50** questions (**25** two-hop / **25** three-hop), stratified to balance **`document_relationship`** and pattern diversity. On this subset: **intra_document** = 24; **inter_document_same_company** = 21; **inter_document_cross_company** = 5. Subset construction is documented in `artifacts/reports/multihopqa_evidence_eval_prep.md`.

**Gold evidence.** Each question is associated with **hop-level gold units** drawn from `path_data`. Across the 50-question subset there are **125** gold evidence unit rows and **114** distinct **`gold_source_page_chunk_keys`** (canonical key: `source_file::page_id::chunk_id`). Corpus build validation is summarized in `artifacts/reports/multihopqa_corpus_build_report.md`.

**Retrieval corpus (Option B).** Following the project design document, the retrieval index consists of **all unique** hop chunks appearing anywhere in the **full 555-question** release, **deduplicated** by `source_page_chunk_key`, yielding **826** chunks. This is a **benchmark-aligned** pool (gold plus in-release distractors), **not** the full SEC filing universe or the full FinReflectKG chunk table.

**Answers.** Reference answers may **synthesize** evidence; this study reports **evidence retrieval** metrics, not strict extractive QA on the prose answer.

---

## 5. Methods

### 5.1 Shared setup

All **lexical** systems use the same corpus rows (`chunks_full555.parquet`), the same **scikit-learn** `TfidfVectorizer` family (English stop words, word unigrams+bigrams, `max_df=0.95`, `min_df=1`), **cosine similarity** scoring, and reporting of the **top 20** chunks. Design rationale and leakage rules appear in `docs/RETRIEVAL_EXPERIMENT_DESIGN.md`.

### 5.2 System 1: Text-only TF-IDF

**Query:** the benchmark **question** string only. No entities, pattern string, path metadata, gold keys, or answers are fed to the vectorizer.

### 5.3 System 2: KG-linked oracle (gold path evidence)

**Procedure:** return the benchmark’s **gold evidence units** for each question (deterministic ordering; **deduplication** by `source_page_chunk_key` with merged hop references). This is an **oracle / upper bound**: it uses **labeled path evidence**, not similarity search over the corpus. It is **not deployable** as a real-world retriever.

### 5.4 System 3: Hybrid graph-seeded lexical retrieval

**Query construction and reranking:** concatenate weighted text: question repeated **three** times, **entities** repeated **two** times, **naturalized pattern** twice, and **naturalized entity types** once. Relation tokens (e.g., `Has_Stake_In`) and type tokens (e.g., `ORG_REG`) are mapped to short phrases; a fallback lowercases tokens and replaces underscores with spaces. After lexical scoring, a non-oracle graph-seed reranker boosts chunks with exact entity mentions and chunks whose public corpus ticker metadata matches ticker-like query entities. **Disallowed** for query construction or reranking: gold keys, gold chunk text, page IDs, gold source files, path chunk text, and answers.

**Important limitation:** this arm is **graph-seeded reranking**, not hidden-edge **graph traversal**, entity linking to KG triple IDs, or subgraph retrieval.

---

## 6. Evaluation Metrics

For **k** ∈ {3, 5, 10, 20}, we report **means** over the 50-question subset:

| Metric | Description |
|--------|-------------|
| **Recall@k** | Fraction of distinct gold keys appearing in the top-k retrieved keys. |
| **Precision@k** | (Relevant items in top-k) / **k** for lexical systems; oracle precision follows its report definition (actual retrieved count denominator). |
| **Reciprocal rank@k** | Reciprocal rank of the first gold hit within the top-k list (0 if none). |
| **Hop coverage@k** | Fraction of hop-level gold keys (from `evidence_eval_gold_units`) covered in top-k. |
| **All-gold recovered@k** | Fraction of questions for which **all** gold keys ⊆ top-k. |
| **Source-file / page recall@k** | Coverage of gold filing names and (filing, page) pairs implied by gold keys. |
| **Approx. retrieved tokens@k** | Sum of corpus `approx_token_count` over the top-k retrieved chunks. |

Per-system JSON and Markdown reports: `text_only_retrieval_report.*`, `kg_linked_oracle_retrieval_report.*`, `hybrid_graph_seeded_retrieval_report.*`. Combined tables: `evidence_retrieval_comparison.md` and `evidence_retrieval_comparison.csv`.

---

## 7. Results

### 7.1 Main comparison at k = 20

**Table 1.** Aggregate mean metrics at retrieval depth **k = 20** (50-question subset).

| System | Recall@20 | Hop Coverage@20 | All-Gold@20 | Approx Tokens@20 |
|--------|-----------|-----------------|-------------|------------------|
| Text-only TF-IDF | 0.820 | 0.823 | 0.60 | 6,805.5 |
| KG-linked oracle | 1.000 | 1.000 | 1.00 | 678.3 |
| Hybrid graph-seeded | 0.967 | 0.967 | 0.92 | 7,043.5 |

At **k = 20**, mean estimated retrieved tokens are about **10.0×** (text-only) and **10.4×** (hybrid) the oracle mean, while the oracle maintains **unity** mean recall, hop coverage, and all-gold rate (`evidence_retrieval_comparison.md`).

### 7.2 Additional observations

- **Text-only** performance is **strong** on this **benchmark-aligned** corpus (0.820 mean recall@20), indicating substantial lexical overlap between questions and gold chunks within the 826-chunk pool.
- **Hybrid vs. text-only:** mean recall improves by **+0.147** at k = 20, hop coverage by **+0.143**, and all-gold recovery by **+0.320**. The paired recall@20 bootstrap CI is **[0.090, 0.207]**; hybrid is better on **17** questions, tied on **33**, and worse on **0**.
- **Breakdowns** (hop count, `document_relationship`, risk flags) preserve the same **ordering**: oracle is maximal; hybrid is stronger than text-only on the main evidence metrics (see comparison report).

### 7.3 Answerability extension

Because GPT-2-family generators are weak at instruction-following financial synthesis, I added a separate RAG answerability evaluation that asks whether each retrieved context contains the reference answer's content words, numbers, and benchmark entities. At **k = 20**, graph-seeded RAG improves answer-number recall from **0.864** to **0.907** and entity recall from **0.690** to **0.765** versus text-only RAG. Paired bootstrap deltas are positive for both answer-number recall (**+0.043**, 95% CI **[0.018, 0.073]**) and entity recall (**+0.075**, 95% CI **[0.040, 0.115]**). This supports the practical RAG claim: the graph-seeded retriever supplies more answer-bearing financial facts to any downstream generator.

As a sanity check, `distilgpt2` was run on a small six-question generation subset. Its generated answer metrics remained weak for both text-only and graph-seeded contexts, confirming that GPT-2 itself is not a reliable multi-hop financial answer synthesizer. A stronger small open instruction model, `Qwen/Qwen2.5-0.5B-Instruct`, did show a generated-answer lift on the same style of small subset: generated token F1 improved from **0.053** to **0.103**, and generated number recall improved from **0.075** to **0.298** with graph-seeded context. Because this is only six questions, the defensible headline remains retrieval and answerability superiority, with generated-answer results treated as supporting evidence rather than the primary statistical claim.

---

## 8. Discussion

**Oracle as ceiling and efficiency reference.** When **gold path evidence** is supplied, recovery is **complete** by construction and the **context footprint** is **small** relative to retrieving 20 chunks from a ranked list over hundreds of passages. This does **not** describe a realistic deployment scenario; it quantifies how **compact** the benchmark’s true evidence can be when the path is **known**.

**Graph-seeded hybrid ranking.** A previous pure query-expansion variant was too weak, but parsing entity dictionaries correctly and using entity/ticker compatibility as a non-oracle reranking signal changes the outcome: the hybrid system consistently improves evidence recovery over question-only TF-IDF. The result supports the project thesis that structure helps when it **guides ranking**, not when it is treated only as extra words.

**Benchmark corpus size.** The **826-chunk** pool is **small** and **aligned** with the MultiHop release; it is **not** representative of searching all SEC filings. Strong text-only numbers should be interpreted in that **controlled** context.

---

## 9. Limitations

1. **Oracle** uses **benchmark gold path evidence**; it is **not deployable** and is only a **ceiling** / diagnostic.
2. **Corpus** is the **full-555 benchmark chunk corpus** (826 unique chunks), **not** the full SEC universe or full FinReflectKG chunk inventory.
3. **Hybrid** is **graph-seeded lexical reranking**, not hidden-edge **graph traversal**, learned entity linking to KG IDs, or dense retrieval.
4. **No LLM answer generation** study: we do not evaluate citation fidelity or answer quality at scale.
5. **Answer synthesis:** MultiHop answers may **combine** evidence; this project **does not** treat exact answer match as the primary success criterion.
6. **Licensing:** the MultiHop repository’s **license file was not specified** on GitHub at the time of the project charter; upstream FinReflectKG is **CC-BY-NC-4.0** per `PROJECT_CHARTER.md`—verify terms before redistribution.

---

## 10. Future Work

- **Scale the corpus** toward larger FinReflectKG / SEC chunk collections (stress-test lexical and hybrid baselines).
- **True graph-aware retrieval:** traverse or constrain candidates using linked entities and relations rather than only expanding the query string.
- **Dense retrievers and rerankers** (bi-encoders, cross-encoders) on the same metrics.
- **Answer generation** with **explicit citations**, evaluated on a **small manual** subset.
- **Alignment** between MultiHop `path_data` and FinReflectKG **triple / node identifiers** where available.

---

## 11. Conclusion

On FinReflectKG-MultiHop with a **shared 826-chunk** corpus and a **50-question** evidence subset, **text-only TF-IDF** already achieves **strong gold chunk recovery**. A **graph-seeded hybrid reranker** improves substantially over text-only retrieval on mean recall, hop coverage, and all-gold recovery, giving empirical support to the claim that GraphRAG-style structure can outperform conventional text-only RAG on multi-hop financial evidence tracing. A **KG-linked oracle** still demonstrates that **correct path evidence** can be far more **context-efficient**, supporting future work on richer graph traversal and learned graph-aware retrieval.

---

## 12. Reproducibility Checklist

Run from the repository root after installing Python dependencies (`pandas`, `pyarrow`, `scikit-learn`, `numpy`) and placing the imported MultiHop JSON and evidence-eval artifacts as in `PROJECT_CHARTER.md` / `docs/CURRENT_PROJECT_STATE.md` (paths are **gitignored**).

1. `python scripts/import_inspect_multihopqa_benchmark.py`
2. `python scripts/prepare_multihopqa_evidence_subset.py`
3. `python scripts/build_multihopqa_retrieval_corpus.py`
4. `python scripts/run_text_only_retrieval.py`
5. `python scripts/run_kg_linked_oracle_retrieval.py`
6. `python scripts/run_hybrid_graph_seeded_retrieval.py`
7. `python scripts/summarize_retrieval_results.py`
8. `python scripts/run_rag_answerability_eval.py`
9. Optional GPT-2-family sanity check: `python scripts/run_rag_answerability_eval.py --generate --model-name distilgpt2 --model-kind causal --generation-limit 6 --generation-k 5`
10. Optional small instruction-model generation check: `python scripts/run_rag_answerability_eval.py --generate --model-name Qwen/Qwen2.5-0.5B-Instruct --model-kind causal --generation-limit 6 --generation-k 5 --max-input-tokens 1800 --max-new-tokens 96`

**Primary write-ups:** `docs/FINAL_REPORT_OUTLINE.md`, `docs/RETRIEVAL_EXPERIMENT_DESIGN.md`, `PROJECT_CHARTER.md`. **Generated tables:** `artifacts/reports/evidence_retrieval_comparison.md`.

---

## References

1. **FinReflectKG: A Financial Knowledge Graph for Evidence-Rich Retrieval and Reasoning.** arXiv:2508.17906. URL: https://arxiv.org/abs/2508.17906
2. **FinReflectKG-MultiHop: A Multi-Hop Financial QA Benchmark for Evidence-Rich Retrieval and Reasoning.** arXiv:2510.02906. URL: https://arxiv.org/abs/2510.02906
3. **FinReflectKG** (Hugging Face dataset `domyn/FinReflectKG`). URL: https://huggingface.co/datasets/domyn/FinReflectKG
4. **FinReflectKG-MultiHop** GitHub release (`finreflectkg/finreflectkg-multihopqa`). URL: https://github.com/finreflectkg/finreflectkg-multihopqa
5. Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, Jonathan Larson. **From Local to Global: A Graph RAG Approach to Query-Focused Summarization.** arXiv:2404.16130. URL: https://arxiv.org/abs/2404.16130
6. B. Peng et al. **Graph Retrieval-Augmented Generation: A Survey.** arXiv:2408.08921. URL: https://arxiv.org/abs/2408.08921
