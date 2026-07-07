#!/usr/bin/env python3
"""
Hybrid graph-seeded lexical retrieval: TF-IDF over full-555 corpus with weighted
query expansion and graph-aware entity/path reranking.

No gold evidence lookup, oracle, or path_data text in the query.
See docs/RETRIEVAL_EXPERIMENT_DESIGN.md.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "scikit-learn is required. Install with: pip install scikit-learn"
    ) from exc


K_VALUES = (3, 5, 10, 20)
TOP_N = 20
SNIPPET_LEN = 220

REL_MAP = {
    "Has_Stake_In": "has stake in",
    "Discloses": "discloses",
    "Depends_On": "depends on",
    "Subject_To": "subject to",
    "Regulates": "regulates",
    "Works_For": "works for",
    "Member_Of": "member of",
    "Announces": "announces",
}

TYPE_MAP = {
    "ORG_REG": "organization regulator",
    "FIN_METRIC": "financial metric",
    "FIN_INST": "financial instrument",
    "GPE": "geography",
    "ORG": "organization",
    "PERSON": "person",
    "SEGMENT": "segment",
    "COMP": "company",
}


def git_capture(cwd: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        out["branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        out["branch"] = None
    try:
        out["status_short"] = subprocess.check_output(
            ["git", "status", "--short"], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        out["status_short"] = None
    return out


def parse_chunk_key(key: str) -> tuple[str, str, str]:
    parts = str(key).split("::", 2)
    if len(parts) != 3:
        return "", "", ""
    return parts[0], parts[1], parts[2]


def gold_file_page_sets(gold_keys: set[str]) -> tuple[set[str], set[tuple[str, str]]]:
    files: set[str] = set()
    pages: set[tuple[str, str]] = set()
    for k in gold_keys:
        sf, pg, _ = parse_chunk_key(k)
        if sf:
            files.add(sf)
        if sf and pg:
            pages.add((sf, pg))
    return files, pages


def naturalize_token(tok: str) -> str:
    t = tok.strip()
    if not t:
        return ""
    if t in REL_MAP:
        return REL_MAP[t]
    if t in TYPE_MAP:
        return TYPE_MAP[t]
    if "_" in t:
        return t.replace("_", " ").lower()
    return t.lower()


def naturalize_pattern(pattern: str) -> str:
    if not pattern or not str(pattern).strip():
        return ""
    parts = [naturalize_token(seg) for seg in str(pattern).split("->")]
    parts = [p for p in parts if p]
    return " ".join(parts)


def parse_jsonish(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        if not raw.strip():
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw


def parse_str_list(raw: Any) -> list[Any]:
    v = parse_jsonish(raw)
    if isinstance(v, dict):
        return [x for x in v.values() if str(x).strip()]
    if isinstance(v, list):
        return [x for x in v if str(x).strip()]
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, np.ndarray):
        return raw.tolist()
    return []


def entities_blob_from_list(entities: list[Any]) -> str:
    out: list[str] = []
    for e in entities:
        s = str(e).strip()
        if s:
            out.append(s)
    return " ".join(out)


def naturalize_entity_types_list(entity_types: list[Any]) -> str:
    parts: list[str] = []
    for t in entity_types:
        tok = str(t).strip()
        if not tok:
            continue
        if tok in TYPE_MAP:
            parts.append(TYPE_MAP[tok])
        elif "_" in tok:
            parts.append(tok.replace("_", " ").lower())
        else:
            parts.append(tok.lower())
    return " ".join(parts)


def build_hybrid_query(question: str, entities_blob: str, pattern_nat: str, et_nat: str) -> str:
    q = (question or "").strip()
    parts: list[str] = [q] * 3 + [entities_blob] * 2 + [pattern_nat] * 2 + [et_nat]
    joined = " ".join(p.strip() for p in parts if p and str(p).strip())
    if not joined.strip():
        return q
    return joined


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def extract_ticker_candidates(entities: list[Any]) -> set[str]:
    out: set[str] = set()
    for e in entities:
        s = str(e).strip()
        if re.fullmatch(r"[A-Za-z]{1,5}", s):
            out.add(s.upper())
    return out


def graph_seed_boosts(
    entities: list[Any],
    corpus_texts: list[str],
    corpus_tickers: list[str],
) -> np.ndarray:
    """Score non-oracle graph/entity compatibility for each corpus chunk.

    This uses only query-time graph seeds from the benchmark record: entity
    names/tickers and the corpus row's public metadata. It never reads gold
    chunk ids, page ids, source files, answer text, or gold evidence text.
    """
    entity_terms = [normalize_for_match(str(e)) for e in entities if str(e).strip()]
    entity_terms = [e for e in entity_terms if len(e) > 2]
    ticker_terms = extract_ticker_candidates(entities)
    boosts = np.zeros(len(corpus_texts), dtype=float)

    for i, text in enumerate(corpus_texts):
        tl = normalize_for_match(text)
        score = 0.0
        for ent in entity_terms:
            if ent and ent in tl:
                score += 0.08
        if ticker_terms and str(corpus_tickers[i]).upper() in ticker_terms:
            score += 0.12
        boosts[i] = score

    return boosts


def recall_at_k(gold: set[str], top_keys: list[str], k: int) -> float:
    if not gold:
        return 0.0
    topk = set(top_keys[:k])
    return len(gold & topk) / len(gold)


def precision_at_k(gold: set[str], top_keys: list[str], k: int) -> float:
    topk = top_keys[:k]
    if not topk:
        return 0.0
    rel = sum(1 for x in topk if x in gold)
    return rel / k


def reciprocal_rank_at_k(gold: set[str], top_keys: list[str], k: int) -> float:
    for i, key in enumerate(top_keys[:k], start=1):
        if key in gold:
            return 1.0 / i
    return 0.0


def hop_coverage_at_k(hop_keys: list[str], top_keys: list[str], k: int) -> float:
    if not hop_keys:
        return 0.0
    topk = set(top_keys[:k])
    hits = sum(1 for h in hop_keys if h in topk)
    return hits / len(hop_keys)


def all_gold_recovered_at_k(gold: set[str], top_keys: list[str], k: int) -> float:
    if not gold:
        return 0.0
    topk = set(top_keys[:k])
    return 1.0 if gold <= topk else 0.0


def source_file_recall_at_k(
    gold_files: set[str],
    retrieved_files: list[str],
    k: int,
) -> float:
    if not gold_files:
        return 0.0
    got = set(retrieved_files[:k])
    return len(gold_files & got) / len(gold_files)


def page_recall_at_k(
    gold_pages: set[tuple[str, str]],
    retrieved_files: list[str],
    retrieved_pages: list[str],
    k: int,
) -> float:
    if not gold_pages:
        return 0.0
    pairs = {(retrieved_files[i], retrieved_pages[i]) for i in range(min(k, len(retrieved_files)))}
    return len(gold_pages & pairs) / len(gold_pages)


@dataclass
class QuestionResult:
    local_id: Any
    orig_id: Any
    question: str
    hop_count: Any
    document_relationship: str
    risk_multi_year: bool
    risk_causal_lang: bool
    gold_keys: set[str]
    hop_ordered_keys: list[str]
    hybrid_query: str
    pattern_naturalized: str
    entity_types_naturalized: str
    entities_blob: str
    top_keys: list[str]
    top_scores: list[float]
    top_lexical_scores: list[float]
    top_graph_boosts: list[float]
    top_files: list[str]
    top_pages: list[str]
    top_chunk_ids: list[str]
    top_snippets: list[str]
    top_token_counts: list[int]
    metrics: dict[str, dict[str, float]]


def compute_per_k_metrics(
    gold: set[str],
    hop_keys: list[str],
    gold_files: set[str],
    gold_pages: set[tuple[str, str]],
    top_keys: list[str],
    top_files: list[str],
    top_pages: list[str],
    top_tokens: list[int],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in K_VALUES:
        kk = str(k)
        out[kk] = {
            "recall_at_k": recall_at_k(gold, top_keys, k),
            "precision_at_k": precision_at_k(gold, top_keys, k),
            "reciprocal_rank_at_k": reciprocal_rank_at_k(gold, top_keys, k),
            "hop_coverage_at_k": hop_coverage_at_k(hop_keys, top_keys, k),
            "all_gold_recovered_at_k": all_gold_recovered_at_k(gold, top_keys, k),
            "source_file_recall_at_k": source_file_recall_at_k(gold_files, top_files, k),
            "page_recall_at_k": page_recall_at_k(gold_pages, top_files, top_pages, k),
            "retrieved_context_chunks_at_k": float(min(k, len(top_keys))),
            "approx_retrieved_context_tokens_at_k": float(sum(top_tokens[:k])),
        }
    return out


def aggregate_metrics(rows: list[QuestionResult]) -> dict[str, Any]:
    by_k: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    metric_names = [
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank_at_k",
        "hop_coverage_at_k",
        "all_gold_recovered_at_k",
        "source_file_recall_at_k",
        "page_recall_at_k",
        "retrieved_context_chunks_at_k",
        "approx_retrieved_context_tokens_at_k",
    ]
    for r in rows:
        for k, m in r.metrics.items():
            for name in metric_names:
                by_k[k][name].append(m[name])

    agg: dict[str, Any] = {}
    for k in K_VALUES:
        kk = str(k)
        agg[kk] = {name: float(np.mean(by_k[kk][name])) for name in metric_names}
    return agg


def breakdown_by_field(
    rows: list[QuestionResult],
    field_fn: Any,
) -> dict[str, dict[str, dict[str, float]]]:
    groups: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in rows:
        key = str(field_fn(r))
        groups[key].append(r)

    out: dict[str, dict[str, dict[str, float]]] = {}
    for gname, grows in sorted(groups.items()):
        out[gname] = aggregate_metrics(grows)
    return out


def load_text_only_aggregate(root: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = root / "artifacts/reports/text_only_retrieval_report.json"
    if not path.is_file():
        return None, "text-only report not found; skip comparison."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        agg = data.get("aggregate_mean_metrics_by_k")
        if not isinstance(agg, dict):
            return None, "text-only report missing aggregate_mean_metrics_by_k."
        return agg, None
    except (json.JSONDecodeError, OSError):
        return None, "text-only report unreadable; skip comparison."


def comparison_deltas(
    hybrid: dict[str, Any],
    text_only: dict[str, Any],
) -> dict[str, dict[str, float]]:
    keys = ["recall_at_k", "hop_coverage_at_k", "all_gold_recovered_at_k", "approx_retrieved_context_tokens_at_k"]
    out: dict[str, dict[str, float]] = {}
    for kk in (str(k) for k in K_VALUES):
        out[kk] = {}
        h = hybrid.get(kk, {})
        t = text_only.get(kk, {})
        for name in keys:
            out[kk][f"hybrid_minus_text_only_{name}"] = float(h.get(name, 0.0)) - float(t.get(name, 0.0))
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corpus",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/chunks_full555.parquet",
    )
    ap.add_argument(
        "--eval-subset",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/evidence_eval_subset.parquet",
    )
    ap.add_argument(
        "--gold-units",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/evidence_eval_gold_units.parquet",
    )
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=root / "artifacts/retrieval/hybrid_graph_seeded_results.jsonl",
    )
    ap.add_argument(
        "--out-metrics-csv",
        type=Path,
        default=root / "artifacts/results/hybrid_graph_seeded_evidence_metrics.csv",
    )
    ap.add_argument(
        "--out-report-json",
        type=Path,
        default=root / "artifacts/reports/hybrid_graph_seeded_retrieval_report.json",
    )
    ap.add_argument(
        "--out-report-md",
        type=Path,
        default=root / "artifacts/reports/hybrid_graph_seeded_retrieval_report.md",
    )
    args = ap.parse_args()

    for p in (args.corpus, args.eval_subset, args.gold_units):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_report_json.parent.mkdir(parents=True, exist_ok=True)

    df_c = pd.read_parquet(args.corpus)
    df_e = pd.read_parquet(args.eval_subset)
    df_g = pd.read_parquet(args.gold_units)

    corpus_texts = df_c["chunk_text"].fillna("").astype(str).tolist()
    corpus_keys = df_c["source_page_chunk_key"].astype(str).tolist()
    corpus_files = df_c["source_file"].astype(str).tolist()
    corpus_pages = df_c["page_id"].astype(str).tolist()
    corpus_chunk_ids = df_c["chunk_id"].astype(str).tolist()
    corpus_tokens = df_c["approx_token_count"].fillna(0).astype(int).tolist()
    corpus_tickers = df_c["parsed_ticker"].fillna("").astype(str).tolist()

    hop_keys_by_local: dict[Any, list[str]] = defaultdict(list)
    for _, row in df_g.iterrows():
        lid = row.get("local_evidence_eval_id")
        spk = str(row.get("source_page_chunk_key") or "")
        if spk:
            hop_keys_by_local[lid].append(spk)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.95,
        min_df=1,
    )
    X_corpus = vectorizer.fit_transform(corpus_texts)

    results: list[QuestionResult] = []

    for _, erow in df_e.iterrows():
        qtext = str(erow.get("question") or "")
        local_id = erow.get("local_evidence_eval_id")
        orig_id = erow.get("original_question_id")

        keys_raw = erow.get("gold_source_page_chunk_keys")
        if isinstance(keys_raw, str):
            gold_list = json.loads(keys_raw) if keys_raw.strip() else []
        elif isinstance(keys_raw, (list, tuple, np.ndarray)):
            gold_list = list(keys_raw)
        else:
            gold_list = []
        gold_keys = {str(x) for x in gold_list if x}

        hop_keys = hop_keys_by_local.get(local_id, [])
        if not hop_keys:
            hop_keys = sorted(gold_keys)

        ent_list = parse_str_list(erow.get("entities"))
        et_list = parse_str_list(erow.get("entity_types"))
        eblob = entities_blob_from_list(ent_list)
        et_nat = naturalize_entity_types_list(et_list)
        pat_raw = erow.get("pattern")
        pat_nat = naturalize_pattern(str(pat_raw) if pat_raw is not None else "")
        hybrid_q = build_hybrid_query(qtext, eblob, pat_nat, et_nat)
        if not hybrid_q.strip():
            hybrid_q = qtext

        rf_raw = erow.get("risk_flags")
        if isinstance(rf_raw, str):
            try:
                rf = json.loads(rf_raw) if rf_raw.strip() else {}
            except json.JSONDecodeError:
                rf = {}
        elif isinstance(rf_raw, dict):
            rf = rf_raw
        else:
            rf = {}

        X_q = vectorizer.transform([hybrid_q])
        lexical_sims = cosine_similarity(X_q, X_corpus).ravel()
        graph_boost = graph_seed_boosts(ent_list, corpus_texts, corpus_tickers)
        sims = lexical_sims + graph_boost
        n = len(sims)
        if n <= TOP_N:
            top_idx = np.argsort(-sims)
        else:
            top_idx = np.argpartition(-sims, TOP_N - 1)[:TOP_N]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

        top_keys = [corpus_keys[i] for i in top_idx]
        top_scores = [float(sims[i]) for i in top_idx]
        top_lexical_scores = [float(lexical_sims[i]) for i in top_idx]
        top_graph_boosts = [float(graph_boost[i]) for i in top_idx]
        top_files = [corpus_files[i] for i in top_idx]
        top_pages = [corpus_pages[i] for i in top_idx]
        top_cids = [corpus_chunk_ids[i] for i in top_idx]
        top_toks = [corpus_tokens[i] for i in top_idx]
        texts = [corpus_texts[i] for i in top_idx]
        snippets = [t[:SNIPPET_LEN].replace("\n", " ") + ("…" if len(t) > SNIPPET_LEN else "") for t in texts]

        gold_files, gold_pages = gold_file_page_sets(gold_keys)

        metrics = compute_per_k_metrics(
            gold_keys,
            hop_keys,
            gold_files,
            gold_pages,
            top_keys,
            top_files,
            top_pages,
            top_toks,
        )

        results.append(
            QuestionResult(
                local_id=local_id,
                orig_id=orig_id,
                question=qtext,
                hop_count=erow.get("hop_count"),
                document_relationship=str(erow.get("document_relationship") or ""),
                risk_multi_year=bool(rf.get("multi_year")),
                risk_causal_lang=bool(rf.get("causal_or_synthetic_language")),
                gold_keys=gold_keys,
                hop_ordered_keys=hop_keys,
                hybrid_query=hybrid_q,
                pattern_naturalized=pat_nat,
                entity_types_naturalized=et_nat,
                entities_blob=eblob,
                top_keys=top_keys,
                top_scores=top_scores,
                top_lexical_scores=top_lexical_scores,
                top_graph_boosts=top_graph_boosts,
                top_files=top_files,
                top_pages=top_pages,
                top_chunk_ids=top_cids,
                top_snippets=snippets,
                top_token_counts=top_toks,
                metrics=metrics,
            )
        )

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            hits20 = [i + 1 for i, k in enumerate(r.top_keys[:20]) if k in r.gold_keys]
            rec = {
                "local_evidence_eval_id": r.local_id,
                "original_question_id": r.orig_id,
                "question": r.question,
                "hop_count": r.hop_count,
                "document_relationship": r.document_relationship,
                "hybrid_query": r.hybrid_query,
                "pattern_naturalized": r.pattern_naturalized,
                "entity_types_naturalized": r.entity_types_naturalized,
                "entities_blob": r.entities_blob,
                "gold_source_page_chunk_keys": sorted(r.gold_keys),
                "retrieval_top_20": [
                    {
                        "rank": i + 1,
                        "score": r.top_scores[i],
                        "lexical_score": r.top_lexical_scores[i],
                        "graph_seed_boost": r.top_graph_boosts[i],
                        "source_page_chunk_key": r.top_keys[i],
                        "source_file": r.top_files[i],
                        "page_id": r.top_pages[i],
                        "chunk_id": r.top_chunk_ids[i],
                        "snippet": r.top_snippets[i],
                    }
                    for i in range(min(20, len(r.top_keys)))
                ],
                "per_k_metrics": r.metrics,
                "gold_ranks_in_top_20": hits20,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {
            "local_evidence_eval_id": r.local_id,
            "original_question_id": r.orig_id,
            "hop_count": r.hop_count,
            "document_relationship": r.document_relationship,
            "risk_multi_year": r.risk_multi_year,
            "risk_causal_or_synthetic_language": r.risk_causal_lang,
            "num_gold_keys": len(r.gold_keys),
        }
        for k in K_VALUES:
            kk = str(k)
            for name, val in r.metrics[kk].items():
                row[f"{name}_{kk}"] = val
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(args.out_metrics_csv, index=False)

    overall = aggregate_metrics(results)
    by_hop = breakdown_by_field(results, lambda r: r.hop_count)
    by_docrel = breakdown_by_field(results, lambda r: r.document_relationship or "unknown")
    by_my = breakdown_by_field(results, lambda r: "multi_year" if r.risk_multi_year else "not_multi_year")
    by_causal = breakdown_by_field(
        results, lambda r: "causal_or_synthetic_language" if r.risk_causal_lang else "not_causal_lang"
    )

    sorted_by_recall20 = sorted(
        results,
        key=lambda r: r.metrics["20"]["recall_at_k"],
        reverse=True,
    )
    top_success = sorted_by_recall20[:5]
    top_fail = sorted(results, key=lambda r: r.metrics["20"]["recall_at_k"])[:5]

    def example_summary(r: QuestionResult) -> dict[str, Any]:
        return {
            "local_evidence_eval_id": r.local_id,
            "original_question_id": r.orig_id,
            "recall_at_20": r.metrics["20"]["recall_at_k"],
            "reciprocal_rank_at_20": r.metrics["20"]["reciprocal_rank_at_k"],
            "question_preview": r.question[:160] + ("…" if len(r.question) > 160 else ""),
            "gold_keys": sorted(r.gold_keys),
            "first_gold_rank": next(
                (i + 1 for i, k in enumerate(r.top_keys[:20]) if k in r.gold_keys),
                None,
            ),
        }

    text_only_agg, cmp_note = load_text_only_aggregate(root)
    comparison: dict[str, Any] | None = None
    if text_only_agg is not None:
        comparison = {
            "hybrid_minus_text_only_by_k": comparison_deltas(overall, text_only_agg),
            "note": None,
        }
    else:
        comparison = {"hybrid_minus_text_only_by_k": None, "note": cmp_note}

    git_info = git_capture(root)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "query_signal": "hybrid_question_entities_entity_types_pattern",
        "strict_leakage_statement": (
            "Hybrid query uses only question, entities, entity_types, and pattern relation labels. "
            "It does not use gold chunk IDs, gold source/page/chunk metadata, gold chunk text, "
            "answer text, or path_data evidence text."
        ),
        "confirmation_no_oracle_gold_lookup": True,
        "retrieval_method": (
            "sklearn TfidfVectorizer (english stop words, word unigrams+bigrams, max_df=0.95, min_df=1) "
            "+ cosine similarity; weighted query expansion (question x3, entities x2, pattern x2, entity_types x1); "
            "non-oracle graph seed reranking boosts exact entity mentions in chunk text and ticker matches "
            "between query entities and corpus filing metadata"
        ),
        "top_k_stored": TOP_N,
        "k_values_evaluated": list(K_VALUES),
        "inputs": {
            "corpus_parquet": str(args.corpus),
            "eval_subset_parquet": str(args.eval_subset),
            "gold_units_parquet": str(args.gold_units),
        },
        "outputs": {
            "results_jsonl": str(args.out_jsonl),
            "metrics_csv": str(args.out_metrics_csv),
            "report_json": str(args.out_report_json),
            "report_md": str(args.out_report_md),
        },
        "corpus_chunk_count": len(df_c),
        "eval_question_count": len(df_e),
        "aggregate_mean_metrics_by_k": overall,
        "text_only_comparison": comparison,
        "breakdown_by_hop_count": by_hop,
        "breakdown_by_document_relationship": by_docrel,
        "breakdown_by_risk_multi_year": by_my,
        "breakdown_by_risk_causal_or_synthetic_language": by_causal,
        "examples_top_5_success_recall_at_20": [example_summary(r) for r in top_success],
        "examples_top_5_failure_recall_at_20": [example_summary(r) for r in top_fail],
        "limitations": [
            "Lexical expansion can hurt if noisy entities or pattern tokens dominate TF-IDF.",
            "No dense embeddings in this baseline.",
            "No real graph traversal—only structured seed text from the benchmark record.",
            "Corpus is full-555 benchmark chunks (~826), not the full SEC universe.",
        ],
        "git_branch": git_info.get("branch"),
        "git_status_short": git_info.get("status_short"),
    }

    args.out_report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def fmt_agg(agg: dict[str, Any], k: str) -> str:
        m = agg[k]
        return (
            f"| {k} | {m['recall_at_k']:.4f} | {m['precision_at_k']:.4f} | "
            f"{m['reciprocal_rank_at_k']:.4f} | {m['hop_coverage_at_k']:.4f} | "
            f"{m['all_gold_recovered_at_k']:.4f} | {m['source_file_recall_at_k']:.4f} | "
            f"{m['page_recall_at_k']:.4f} | {m['retrieved_context_chunks_at_k']:.1f} | "
            f"{m['approx_retrieved_context_tokens_at_k']:.1f} |"
        )

    md_lines = [
        "# Hybrid graph-seeded lexical retrieval report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "## Inputs",
        "",
        f"- Corpus: `{args.corpus}` ({len(df_c)} chunks)",
        f"- Eval subset: `{args.eval_subset}` ({len(df_e)} questions)",
        f"- Gold units (metrics only): `{args.gold_units}`",
        "",
        "## Method",
        "",
        report["retrieval_method"],
        "",
        "### Query signal (strict)",
        "",
        report["strict_leakage_statement"],
        "",
        "### Oracle / gold lookup",
        "",
        "No oracle gold chunk lookup was used for retrieval; gold units are used only for evaluation metrics.",
        "",
        "## Aggregate mean metrics",
        "",
        "| k | mean recall | mean precision | mean RR@k | mean hop cov | rate all gold | "
        "mean file recall | mean page recall | mean chunks | mean approx tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in K_VALUES:
        md_lines.append(fmt_agg(overall, str(k)))

    if comparison.get("hybrid_minus_text_only_by_k"):
        md_lines.extend(["", "## Comparison vs text-only (hybrid − text-only)", ""])
        md_lines.append("| k | Δ recall | Δ hop cov | Δ all-gold rate | Δ approx tokens |")
        md_lines.append("|---:|---:|---:|---:|---:|")
        d = comparison["hybrid_minus_text_only_by_k"]
        for kk in K_VALUES:
            dk = d[str(kk)]
            md_lines.append(
                f"| {kk} | {dk['hybrid_minus_text_only_recall_at_k']:.4f} | "
                f"{dk['hybrid_minus_text_only_hop_coverage_at_k']:.4f} | "
                f"{dk['hybrid_minus_text_only_all_gold_recovered_at_k']:.4f} | "
                f"{dk['hybrid_minus_text_only_approx_retrieved_context_tokens_at_k']:.1f} |"
            )
    else:
        md_lines.extend(["", "## Comparison vs text-only", "", cmp_note or "text-only report not found; skip comparison."])

    md_lines.extend(["", "## Breakdown by hop_count", ""])
    for hk, agg in by_hop.items():
        md_lines.append(f"### hop_count = {hk}")
        md_lines.append("")
        md_lines.append(
            "| k | mean recall | mean precision | mean RR@k | mean hop cov | rate all gold | "
            "mean file rec | mean page rec | mean chunks | mean approx tok |"
        )
        md_lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for kk in K_VALUES:
            md_lines.append(fmt_agg(agg, str(kk)))
        md_lines.append("")

    md_lines.extend(["## Breakdown by document_relationship", ""])
    for dr, agg in by_docrel.items():
        md_lines.append(f"### {dr}")
        md_lines.append("")
        md_lines.append(
            "| k | mean recall | mean precision | mean RR@k | mean hop cov | rate all gold | "
            "mean file rec | mean page rec | mean chunks | mean approx tok |"
        )
        md_lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for kk in K_VALUES:
            md_lines.append(fmt_agg(agg, str(kk)))
        md_lines.append("")

    md_lines.extend(["## Risk flag breakdowns", "", "### multi_year", ""])
    for label, agg in by_my.items():
        md_lines.append(f"#### {label}")
        md_lines.append("")
        for kk in K_VALUES:
            m = agg[str(kk)]
            md_lines.append(
                f"- k={kk}: recall={m['recall_at_k']:.4f}, hop_cov={m['hop_coverage_at_k']:.4f}, "
                f"RR={m['reciprocal_rank_at_k']:.4f}"
            )
        md_lines.append("")

    md_lines.extend(["### causal_or_synthetic_language", ""])
    for label, agg in by_causal.items():
        md_lines.append(f"#### {label}")
        md_lines.append("")
        for kk in K_VALUES:
            m = agg[str(kk)]
            md_lines.append(
                f"- k={kk}: recall={m['recall_at_k']:.4f}, hop_cov={m['hop_coverage_at_k']:.4f}, "
                f"RR={m['reciprocal_rank_at_k']:.4f}"
            )
        md_lines.append("")

    md_lines.extend(["## Top 5 successes (by recall@20)", ""])
    for ex in report["examples_top_5_success_recall_at_20"]:
        md_lines.append(f"- `{ex['local_evidence_eval_id']}` recall@20={ex['recall_at_20']:.4f} — {ex['question_preview']}")
    md_lines.extend(["", "## Top 5 failures (lowest recall@20)", ""])
    for ex in report["examples_top_5_failure_recall_at_20"]:
        md_lines.append(
            f"- `{ex['local_evidence_eval_id']}` recall@20={ex['recall_at_20']:.4f} "
            f"first_gold_rank={ex['first_gold_rank']} — {ex['question_preview']}"
        )

    md_lines.extend(["", "## Limitations", ""])
    for item in report["limitations"]:
        md_lines.append(f"- {item}")

    args.out_report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "aggregate_mean_metrics_by_k": overall,
                "corpus_chunk_count": len(df_c),
                "eval_n": len(df_e),
                "text_only_comparison_note": cmp_note,
                "comparison_deltas": comparison.get("hybrid_minus_text_only_by_k"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
