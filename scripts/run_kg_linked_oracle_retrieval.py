#!/usr/bin/env python3
"""
Oracle upper-bound retrieval: return benchmark gold path evidence only.

No question text, TF-IDF, BM25, or embeddings. Metrics align with
scripts/run_text_only_retrieval.py (with oracle precision denominator).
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

K_VALUES = (3, 5, 10, 20)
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
        out["branch"] = None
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


def approx_tokens(text: str) -> int:
    if not text or not str(text).strip():
        return 0
    return len(str(text).split())


def recall_at_k(gold: set[str], top_keys: list[str], k: int) -> float:
    if not gold:
        return 0.0
    topk = set(top_keys[:k])
    return len(gold & topk) / len(gold)


def precision_at_k_oracle(gold: set[str], top_keys: list[str], k: int) -> float:
    """Denominator = actual retrieved count (min(k, len(top_keys))), not padded k."""
    n = min(k, len(top_keys))
    if n == 0:
        return 0.0
    topk = top_keys[:n]
    rel = sum(1 for x in topk if x in gold)
    return rel / n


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
    n = min(k, len(retrieved_files))
    got = set(retrieved_files[:n])
    return len(gold_files & got) / len(gold_files)


def page_recall_at_k(
    gold_pages: set[tuple[str, str]],
    retrieved_files: list[str],
    retrieved_pages: list[str],
    k: int,
) -> float:
    if not gold_pages:
        return 0.0
    n = min(k, len(retrieved_files))
    pairs = {(retrieved_files[i], retrieved_pages[i]) for i in range(n)}
    return len(gold_pages & pairs) / len(gold_pages)


def _hop_index_sort(row: pd.Series) -> int:
    hi = row.get("hop_index")
    try:
        if hi is None or (isinstance(hi, float) and np.isnan(hi)):
            return 0
        return int(hi)
    except (TypeError, ValueError):
        return 0


def sort_gold_units_frame(sub: pd.DataFrame) -> pd.DataFrame:
    out = sub.copy()
    out["_hop_sort"] = out.apply(_hop_index_sort, axis=1)
    out["_rk_sort"] = out["relationship_key"].fillna("").astype(str)
    out["_spk_sort"] = out["source_page_chunk_key"].fillna("").astype(str)
    return out.sort_values(by=["_hop_sort", "_rk_sort", "_spk_sort"], kind="mergesort")


@dataclass
class OracleChunk:
    source_page_chunk_key: str
    source_file: str
    page_id: str
    chunk_id: str
    chunk_text: str
    hop_refs: list[dict[str, Any]]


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
    top_files: list[str]
    top_pages: list[str]
    top_chunk_ids: list[str]
    top_snippets: list[str]
    top_token_counts: list[int]
    deduped_chunks: list[OracleChunk]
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
        n_take = min(k, len(top_keys))
        out[kk] = {
            "recall_at_k": recall_at_k(gold, top_keys, k),
            "precision_at_k": precision_at_k_oracle(gold, top_keys, k),
            "reciprocal_rank_at_k": reciprocal_rank_at_k(gold, top_keys, k),
            "hop_coverage_at_k": hop_coverage_at_k(hop_keys, top_keys, k),
            "all_gold_recovered_at_k": all_gold_recovered_at_k(gold, top_keys, k),
            "source_file_recall_at_k": source_file_recall_at_k(gold_files, top_files, k),
            "page_recall_at_k": page_recall_at_k(gold_pages, top_files, top_pages, k),
            "retrieved_context_chunks_at_k": float(n_take),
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


def build_deduped_oracle_order(units_df: pd.DataFrame) -> list[OracleChunk]:
    """units_df: rows for one question, sorted by hop_index, relationship_key, spk."""
    ordered: list[OracleChunk] = []
    key_to_idx: dict[str, int] = {}

    for _, row in units_df.iterrows():
        spk = str(row.get("source_page_chunk_key") or "")
        if not spk:
            continue
        sf = str(row.get("source_file") or "")
        pg = str(row.get("page_id") or "")
        ck = str(row.get("chunk_id") or "")
        ct = row.get("chunk_text")
        text = ct if isinstance(ct, str) else ""
        href = {
            "hop_index": row.get("hop_index"),
            "relationship_key": row.get("relationship_key"),
        }
        if spk not in key_to_idx:
            key_to_idx[spk] = len(ordered)
            ordered.append(
                OracleChunk(
                    source_page_chunk_key=spk,
                    source_file=sf,
                    page_id=pg,
                    chunk_id=ck,
                    chunk_text=text,
                    hop_refs=[href],
                )
            )
        else:
            ordered[key_to_idx[spk]].hop_refs.append(href)

    return ordered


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
        default=root / "artifacts/retrieval/kg_linked_oracle_results.jsonl",
    )
    ap.add_argument(
        "--out-metrics-csv",
        type=Path,
        default=root / "artifacts/results/kg_linked_oracle_evidence_metrics.csv",
    )
    ap.add_argument(
        "--out-report-json",
        type=Path,
        default=root / "artifacts/reports/kg_linked_oracle_retrieval_report.json",
    )
    ap.add_argument(
        "--out-report-md",
        type=Path,
        default=root / "artifacts/reports/kg_linked_oracle_retrieval_report.md",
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

    token_by_key: dict[str, int] = {}
    for _, row in df_c.iterrows():
        k = str(row.get("source_page_chunk_key") or "")
        if not k:
            continue
        tc = row.get("approx_token_count")
        if tc is not None and not (isinstance(tc, float) and np.isnan(tc)):
            token_by_key[k] = int(tc)
        else:
            token_by_key[k] = approx_tokens(str(row.get("chunk_text") or ""))

    units_by_local: dict[Any, pd.DataFrame] = {}
    for lid, sub in df_g.groupby("local_evidence_eval_id"):
        units_by_local[lid] = sort_gold_units_frame(sub)

    hop_keys_by_local: dict[Any, list[str]] = defaultdict(list)
    for lid, sub in units_by_local.items():
        for _, row in sub.iterrows():
            spk = str(row.get("source_page_chunk_key") or "")
            if spk:
                hop_keys_by_local[lid].append(spk)

    results: list[QuestionResult] = []
    warnings: list[str] = []

    for _, erow in df_e.iterrows():
        local_id = erow.get("local_evidence_eval_id")
        orig_id = erow.get("original_question_id")
        qtext = str(erow.get("question") or "")

        keys_raw = erow.get("gold_source_page_chunk_keys")
        if isinstance(keys_raw, str):
            gold_list = json.loads(keys_raw) if keys_raw.strip() else []
        elif isinstance(keys_raw, (list, tuple, np.ndarray)):
            gold_list = list(keys_raw)
        else:
            gold_list = []
        gold_keys = {str(x) for x in gold_list if x}

        sub = units_by_local.get(local_id)
        if sub is None or sub.empty:
            warnings.append(f"No gold units for local_evidence_eval_id={local_id}")
            deduped: list[OracleChunk] = []
        else:
            deduped = build_deduped_oracle_order(sub)

        hop_keys = hop_keys_by_local.get(local_id, [])

        top_keys = [c.source_page_chunk_key for c in deduped]
        top_files = [c.source_file for c in deduped]
        top_pages = [c.page_id for c in deduped]
        top_chunk_ids = [c.chunk_id for c in deduped]
        top_snippets = []
        top_tokens = []
        for c in deduped:
            t = c.chunk_text
            top_snippets.append(t[:SNIPPET_LEN].replace("\n", " ") + ("…" if len(t) > SNIPPET_LEN else ""))
            top_tokens.append(token_by_key.get(c.source_page_chunk_key, approx_tokens(t)))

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

        gold_files, gold_pages = gold_file_page_sets(gold_keys)
        metrics = compute_per_k_metrics(
            gold_keys,
            hop_keys,
            gold_files,
            gold_pages,
            top_keys,
            top_files,
            top_pages,
            top_tokens,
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
                top_keys=top_keys,
                top_files=top_files,
                top_pages=top_pages,
                top_chunk_ids=top_chunk_ids,
                top_snippets=top_snippets,
                top_token_counts=top_tokens,
                deduped_chunks=deduped,
                metrics=metrics,
            )
        )

        set_top = set(top_keys)
        if gold_keys and set_top != gold_keys:
            missing = gold_keys - set_top
            extra = set_top - gold_keys
            if missing:
                warnings.append(
                    f"local_id={local_id}: gold_keys not in deduped oracle order: {sorted(missing)[:5]}"
                )
            if extra:
                warnings.append(f"local_id={local_id}: oracle chunks not in eval gold_keys: {sorted(extra)[:5]}")

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            rec = {
                "local_evidence_eval_id": r.local_id,
                "original_question_id": r.orig_id,
                "question": r.question,
                "hop_count": r.hop_count,
                "document_relationship": r.document_relationship,
                "gold_source_page_chunk_keys": sorted(r.gold_keys),
                "retrieval_method": "benchmark_gold_path_evidence_oracle",
                "oracle_evidence_deduped": [
                    {
                        "rank": i + 1,
                        "score": 1.0,
                        "source_page_chunk_key": c.source_page_chunk_key,
                        "source_file": c.source_file,
                        "page_id": c.page_id,
                        "chunk_id": c.chunk_id,
                        "snippet": r.top_snippets[i] if i < len(r.top_snippets) else "",
                        "hop_references": c.hop_refs,
                    }
                    for i, c in enumerate(r.deduped_chunks)
                ],
                "per_k_metrics": r.metrics,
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
            "num_deduped_oracle_chunks": len(r.top_keys),
            "num_gold_unit_hops": len(r.hop_ordered_keys),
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

    def example_block(r: QuestionResult) -> dict[str, Any]:
        return {
            "local_evidence_eval_id": r.local_id,
            "original_question_id": r.orig_id,
            "question_preview": r.question[:200] + ("…" if len(r.question) > 200 else ""),
            "deduped_gold_evidence": [
                {
                    "rank": i + 1,
                    "source_page_chunk_key": c.source_page_chunk_key,
                    "hop_references": c.hop_refs,
                    "snippet": r.top_snippets[i] if i < len(r.top_snippets) else "",
                }
                for i, c in enumerate(r.deduped_chunks[:8])
            ],
        }

    example_qs = [results[i] for i in range(min(5, len(results)))]

    gold_unit_row_count = len(df_g)
    unique_gold_chunks_global = df_g["source_page_chunk_key"].astype(str).nunique()

    git_info = git_capture(root)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oracle_statement": (
            "This is an oracle upper-bound evidence condition, not a deployable retrieval baseline."
        ),
        "confirmation": (
            "No model answering, vector indexing, hybrid retrieval, or text search was run. "
            "Evidence lists are taken directly from benchmark gold path units."
        ),
        "retrieval_method": "benchmark-provided gold path evidence (evidence_eval_gold_units.parquet)",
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
        "eval_question_count": len(df_e),
        "gold_evidence_unit_row_count": gold_unit_row_count,
        "unique_gold_chunk_keys_in_gold_units": int(unique_gold_chunks_global),
        "aggregate_mean_metrics_by_k": overall,
        "breakdown_by_hop_count": by_hop,
        "breakdown_by_document_relationship": by_docrel,
        "breakdown_by_risk_multi_year": by_my,
        "breakdown_by_risk_causal_or_synthetic_language": by_causal,
        "examples_gold_evidence": [example_block(r) for r in example_qs],
        "limitations": [
            "Uses benchmark gold path evidence; not learned or retrieved.",
            "Cannot be compared fairly to realistic retrievers (ceiling / diagnostic only).",
            "Useful as a ceiling and context-size reference for the same metric schema.",
        ],
        "warnings": warnings,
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
            f"{m['page_recall_at_k']:.4f} | {m['retrieved_context_chunks_at_k']:.2f} | "
            f"{m['approx_retrieved_context_tokens_at_k']:.1f} |"
        )

    md_lines = [
        "# KG-linked oracle (gold path evidence) report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "## Inputs",
        "",
        f"- Corpus (token lookup only): `{args.corpus}`",
        f"- Eval subset: `{args.eval_subset}`",
        f"- Gold units: `{args.gold_units}`",
        "",
        "## Counts",
        "",
        f"- Eval questions: **{len(df_e)}**",
        f"- Gold evidence unit rows: **{gold_unit_row_count}**",
        f"- Unique gold chunk keys (global in gold units): **{unique_gold_chunks_global}**",
        "",
        "## Method",
        "",
        report["retrieval_method"],
        "",
        "### Oracle statement",
        "",
        report["oracle_statement"],
        "",
        "### Operations not performed",
        "",
        report["confirmation"],
        "",
        "## Aggregate mean metrics",
        "",
        "| k | mean recall | mean precision | mean RR@k | mean hop cov | rate all gold | "
        "mean file recall | mean page recall | mean chunks | mean approx tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in K_VALUES:
        md_lines.append(fmt_agg(overall, str(k)))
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

    md_lines.extend(["## Risk flag breakdowns (summary)", ""])
    for label, agg in by_my.items():
        md_lines.append(f"### multi_year: {label}")
        for kk in K_VALUES:
            m = agg[str(kk)]
            md_lines.append(
                f"- k={kk}: recall={m['recall_at_k']:.4f}, precision={m['precision_at_k']:.4f}, "
                f"hop_cov={m['hop_coverage_at_k']:.4f}"
            )
        md_lines.append("")
    for label, agg in by_causal.items():
        md_lines.append(f"### causal_or_synthetic_language: {label}")
        for kk in K_VALUES:
            m = agg[str(kk)]
            md_lines.append(
                f"- k={kk}: recall={m['recall_at_k']:.4f}, precision={m['precision_at_k']:.4f}, "
                f"hop_cov={m['hop_coverage_at_k']:.4f}"
            )
        md_lines.append("")

    md_lines.extend(["## Examples (first 5 eval questions, deduped gold evidence)", ""])
    for ex in report["examples_gold_evidence"]:
        md_lines.append(f"### `{ex['local_evidence_eval_id']}`")
        md_lines.append("")
        md_lines.append(f"*{ex['question_preview']}*")
        md_lines.append("")
        for g in ex["deduped_gold_evidence"]:
            md_lines.append(
                f"- rank {g['rank']}: `{g['source_page_chunk_key']}` — hops: {g['hop_references']}"
            )
            md_lines.append(f"  - snippet: {g['snippet'][:120]}…" if len(g["snippet"]) > 120 else f"  - snippet: {g['snippet']}")
        md_lines.append("")

    if warnings:
        md_lines.extend(["## Warnings", ""])
        md_lines.extend(f"- {w}" for w in warnings[:30])
        md_lines.append("")

    md_lines.extend(["## Limitations", ""])
    for item in report["limitations"]:
        md_lines.append(f"- {item}")

    args.out_report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "aggregate_mean_metrics_by_k": overall,
                "eval_question_count": len(df_e),
                "gold_evidence_unit_row_count": gold_unit_row_count,
                "warnings_count": len(warnings),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
