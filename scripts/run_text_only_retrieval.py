#!/usr/bin/env python3
"""
Lexical TF-IDF + cosine retrieval over MultiHop full-555 chunk corpus.

Query signal: question text only (no KG, gold keys, answers, or metadata).
See docs/RETRIEVAL_EXPERIMENT_DESIGN.md.
"""

from __future__ import annotations

import argparse
import json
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


def hop_coverage_at_k(
    hop_keys: list[str],
    top_keys: list[str],
    k: int,
) -> float:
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
    top_keys: list[str]
    top_scores: list[float]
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
        topk_keys = top_keys[:k]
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
        default=root / "artifacts/retrieval/text_only_results.jsonl",
    )
    ap.add_argument(
        "--out-metrics-csv",
        type=Path,
        default=root / "artifacts/results/text_only_evidence_metrics.csv",
    )
    ap.add_argument(
        "--out-report-json",
        type=Path,
        default=root / "artifacts/reports/text_only_retrieval_report.json",
    )
    ap.add_argument(
        "--out-report-md",
        type=Path,
        default=root / "artifacts/reports/text_only_retrieval_report.md",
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
        risk_my = bool(rf.get("multi_year"))
        risk_causal = bool(rf.get("causal_or_synthetic_language"))

        X_q = vectorizer.transform([qtext])
        sims = cosine_similarity(X_q, X_corpus).ravel()
        n = len(sims)
        if n <= TOP_N:
            top_idx = np.argsort(-sims)
        else:
            top_idx = np.argpartition(-sims, TOP_N - 1)[:TOP_N]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

        top_keys = [corpus_keys[i] for i in top_idx]
        top_scores = [float(sims[i]) for i in top_idx]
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
                risk_multi_year=risk_my,
                risk_causal_lang=risk_causal,
                gold_keys=gold_keys,
                hop_ordered_keys=hop_keys,
                top_keys=top_keys,
                top_scores=top_scores,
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
                "gold_source_page_chunk_keys": sorted(r.gold_keys),
                "retrieval_top_20": [
                    {
                        "rank": i + 1,
                        "score": r.top_scores[i],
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

    git_info = git_capture(root)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "query_signal": "question_text_only",
        "strict_leakage_statement": (
            "Retrieval used only the question string. No answer text, entities, pattern, "
            "document_relationship, path_data, gold keys, gold chunk text, or chunk metadata "
            "was fed into the query vectorizer."
        ),
        "confirmation_no_kg_metadata_in_retrieval": True,
        "retrieval_method": "sklearn TfidfVectorizer (english stop words, word unigrams+bigrams) + cosine similarity",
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
        "breakdown_by_hop_count": by_hop,
        "breakdown_by_document_relationship": by_docrel,
        "breakdown_by_risk_multi_year": by_my,
        "breakdown_by_risk_causal_or_synthetic_language": by_causal,
        "examples_top_5_success_recall_at_20": [example_summary(r) for r in top_success],
        "examples_top_5_failure_recall_at_20": [example_summary(r) for r in top_fail],
        "limitations": [
            "Corpus is the full-555 benchmark chunk set (~826 chunks), not the full SEC filing universe.",
            "Lexical TF-IDF can look strong on a small, domain-focused corpus versus open-domain RAG.",
            "No dense embeddings or semantic retrieval in this baseline.",
            "No graph or hybrid retrieval comparison in this run.",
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
        "# Text-only lexical retrieval report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "## Inputs",
        "",
        f"- Corpus: `{args.corpus}` ({len(df_c)} chunks)",
        f"- Eval subset: `{args.eval_subset}` ({len(df_e)} questions)",
        f"- Gold units: `{args.gold_units}`",
        "",
        "## Method",
        "",
        report["retrieval_method"],
        "",
        "### Query signal (strict)",
        "",
        report["strict_leakage_statement"],
        "",
        "### KG / metadata",
        "",
        "No KG metadata, gold keys, answers, or chunk metadata were used to form the retrieval query.",
        "",
        "## Aggregate mean metrics",
        "",
        "| k | mean recall | mean precision | mean RR@k | mean hop cov | rate all gold | "
        "mean file recall | mean page recall | mean chunks | mean approx tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in K_VALUES:
        md_lines.append(fmt_agg(overall, str(k)))
    md_lines.extend(
        [
            "",
            "## Breakdown by hop_count",
            "",
        ]
    )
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

    md_lines.extend(
        [
            "## Risk flag breakdowns",
            "",
            "### multi_year",
            "",
        ]
    )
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

    md_lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for item in report["limitations"]:
        md_lines.append(f"- {item}")
    md_lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{args.out_jsonl}`",
            f"- `{args.out_metrics_csv}`",
            "",
        ]
    )

    args.out_report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"aggregate_mean_metrics_by_k": overall, "corpus_chunk_count": len(df_c), "eval_n": len(df_e)}, indent=2))


if __name__ == "__main__":
    main()
