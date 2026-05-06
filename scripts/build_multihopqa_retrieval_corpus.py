#!/usr/bin/env python3
"""
Build Option B MultiHop retrieval corpus (full 555) and eval subset parquet tables.

Does not run retrieval, vector indexing, model answering, or evaluation.
See docs/RETRIEVAL_EXPERIMENT_DESIGN.md.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


pandas = _require("pandas")

HOP_REL_RE = re.compile(r"^hop_(\d+)_rel$")
SOURCE_FILE_RE = re.compile(r"^(.+?)_10[kK]_(\d{4})\.pdf$", re.I)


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


def iter_hop_rels(path_data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(path_data, dict):
        return []
    keys = [k for k in path_data if HOP_REL_RE.match(str(k))]
    keys.sort(key=lambda k: int(HOP_REL_RE.match(str(k)).group(1)))  # type: ignore[union-attr]
    return [(k, path_data[k]) for k in keys if isinstance(path_data[k], dict)]


def parse_source_file(fn: str) -> tuple[str | None, int | None]:
    if not fn:
        return None, None
    m = SOURCE_FILE_RE.match(fn.strip())
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def chunk_key(sf: str, pg: str, ck: str) -> str:
    return f"{sf}::{pg}::{ck}"


def approx_tokens(text: str) -> int:
    if not text or not text.strip():
        return 0
    return len(text.split())


def build_corpus_rows(
    questions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate hop chunks by source_page_chunk_key."""
    aggs: dict[str, dict[str, Any]] = {}
    total_hop_occurrences = 0
    malformed_questions = 0
    skipped_incomplete_key = 0

    for q in questions:
        qid = q.get("question_id")
        hop_count_q = int(q.get("hop_count") or 0)
        doc_rel = str(q.get("document_relationship") or "")
        pattern = str(q.get("pattern") or "")
        pd = q.get("path_data")
        if not isinstance(pd, dict):
            malformed_questions += 1
            continue
        hops = iter_hop_rels(pd)
        if not hops:
            malformed_questions += 1
            continue

        for _rel_key, hop in hops:
            total_hop_occurrences += 1
            sf = str(hop.get("source_file") or "").strip()
            pg = str(hop.get("page_id") or "").strip()
            ck = str(hop.get("chunk_id") or "").strip()
            ct = hop.get("chunk_text")
            text = ct if isinstance(ct, str) else ""
            if not sf or not pg or not ck:
                skipped_incomplete_key += 1
                continue
            spk = chunk_key(sf, pg, ck)

            if spk not in aggs:
                aggs[spk] = {
                    "source_file": sf,
                    "page_id": pg,
                    "chunk_id": ck,
                    "chunk_text": text,
                    "text_variants": {text},
                    "question_ids": set(),
                    "hop_counts": set(),
                    "doc_rels": set(),
                    "patterns": set(),
                    "hop_occurrence_count": 0,
                    "conflict_resolution_events": 0,
                }
            a = aggs[spk]
            a["hop_occurrence_count"] += 1
            a["question_ids"].add(qid)
            if hop_count_q:
                a["hop_counts"].add(hop_count_q)
            if doc_rel:
                a["doc_rels"].add(doc_rel)
            if pattern:
                a["patterns"].add(pattern)

            prior = a["chunk_text"]
            if text == prior:
                a["text_variants"].add(text)
            elif not prior.strip() and text.strip():
                a["chunk_text"] = text
                a["text_variants"].add(text)
            elif text.strip() and text != prior:
                a["text_variants"].add(text)
                a["conflict_resolution_events"] += 1
                if len(text) > len(prior):
                    a["chunk_text"] = text
            else:
                a["text_variants"].add(text)

    keys_with_conflicts = sum(1 for a in aggs.values() if len(a["text_variants"]) > 1)
    extra_hop_hits = sum(max(0, a["hop_occurrence_count"] - 1) for a in aggs.values())

    rows: list[dict[str, Any]] = []
    empty_text = 0
    for spk, a in sorted(aggs.items(), key=lambda x: x[0]):
        txt = a["chunk_text"]
        if not str(txt).strip():
            empty_text += 1
        qids = sorted(a["question_ids"], key=lambda x: (x is None, x))
        occ = a["hop_occurrence_count"]
        row = {
            "source_page_chunk_key": spk,
            "source_file": a["source_file"],
            "page_id": a["page_id"],
            "chunk_id": a["chunk_id"],
            "chunk_text": txt,
            "parsed_ticker": parse_source_file(a["source_file"])[0],
            "parsed_year": parse_source_file(a["source_file"])[1],
            "char_count": len(txt),
            "approx_token_count": approx_tokens(txt),
            "question_count_using_chunk": len(a["question_ids"]),
            "hop_count_values_using_chunk": json.dumps(sorted(a["hop_counts"])),
            "document_relationship_values_using_chunk": json.dumps(sorted(a["doc_rels"])),
            "original_question_ids_using_chunk": json.dumps(qids),
            "patterns_using_chunk": json.dumps(sorted(a["patterns"])),
            "hop_occurrence_count": occ,
            "extra_hop_hits_after_first": max(0, occ - 1),
            "corpus_text_conflict_resolution_events": a["conflict_resolution_events"],
            "corpus_distinct_text_variants_seen": len(a["text_variants"]),
        }
        rows.append(row)

    stats = {
        "total_questions_input": len(questions),
        "total_hop_evidence_occurrences": total_hop_occurrences,
        "skipped_hops_incomplete_file_page_chunk": skipped_incomplete_key,
        "unique_chunk_keys": len(aggs),
        "malformed_questions_no_hops": malformed_questions,
        "keys_with_multiple_distinct_text_variants": keys_with_conflicts,
        "sum_extra_hop_hits_same_key": extra_hop_hits,
        "empty_chunk_text_rows": empty_text,
        "sum_conflict_resolution_events": sum(a["conflict_resolution_events"] for a in aggs.values()),
    }
    return rows, stats


def flatten_eval_items(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    eval_rows: list[dict[str, Any]] = []
    gold_unit_rows: list[dict[str, Any]] = []
    malformed = 0

    for it in items:
        if not str(it.get("question") or "").strip():
            malformed += 1
        rf = it.get("risk_flags")
        rf_s = json.dumps(rf, ensure_ascii=False) if isinstance(rf, dict) else json.dumps({})

        keys = it.get("gold_source_page_chunk_keys") or []
        if not isinstance(keys, list):
            keys = []

        eval_rows.append(
            {
                "local_evidence_eval_id": it.get("local_evidence_eval_id"),
                "original_question_id": it.get("original_question_id"),
                "question": it.get("question"),
                "answer": it.get("answer"),
                "hop_count": it.get("hop_count"),
                "document_relationship": it.get("document_relationship"),
                "pattern": it.get("pattern"),
                "entities": json.dumps(it.get("entities") or [], ensure_ascii=False),
                "entity_types": json.dumps(it.get("entity_types") or [], ensure_ascii=False),
                "parsed_years": json.dumps(it.get("parsed_years") or []),
                "parsed_tickers": json.dumps(it.get("parsed_tickers") or []),
                "parsed_source_files": json.dumps(it.get("parsed_source_files") or []),
                "gold_source_page_chunk_keys": json.dumps(keys),
                "gold_source_files": json.dumps(it.get("gold_source_files") or []),
                "gold_page_ids": json.dumps(it.get("gold_page_ids") or []),
                "gold_chunk_ids": json.dumps(it.get("gold_chunk_ids") or []),
                "num_gold_evidence_units": it.get("num_gold_evidence_units"),
                "source_dataset": it.get("source_dataset"),
                "answer_style": it.get("answer_style"),
                "primary_eval_target": it.get("primary_eval_target"),
                "risk_flags": rf_s,
                "needs_manual_review": it.get("needs_manual_review"),
            }
        )

        for u in it.get("gold_evidence_units") or []:
            if not isinstance(u, dict):
                continue
            sf = str(u.get("source_file") or "")
            spk = str(u.get("source_page_chunk_key") or "")
            tkr, yr = parse_source_file(sf)
            gold_unit_rows.append(
                {
                    "local_evidence_eval_id": it.get("local_evidence_eval_id"),
                    "original_question_id": it.get("original_question_id"),
                    "hop_index": u.get("hop_index"),
                    "relationship_key": u.get("relationship_key"),
                    "source_page_chunk_key": spk,
                    "source_file": sf,
                    "page_id": u.get("page_id"),
                    "chunk_id": u.get("chunk_id"),
                    "chunk_text": u.get("chunk_text") if isinstance(u.get("chunk_text"), str) else "",
                    "parsed_ticker": tkr,
                    "parsed_year": yr,
                }
            )

    return eval_rows, gold_unit_rows, malformed


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--master-json",
        type=Path,
        default=root / "data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json",
    )
    ap.add_argument(
        "--evidence-eval-json",
        type=Path,
        default=root / "artifacts/eval/multihopqa_evidence_eval_subset.json",
    )
    ap.add_argument(
        "--out-corpus",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/chunks_full555.parquet",
    )
    ap.add_argument(
        "--out-eval",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/evidence_eval_subset.parquet",
    )
    ap.add_argument(
        "--out-gold-units",
        type=Path,
        default=root / "data/processed/multihopqa_corpus/evidence_eval_gold_units.parquet",
    )
    ap.add_argument(
        "--report-json",
        type=Path,
        default=root / "artifacts/reports/multihopqa_corpus_build_report.json",
    )
    ap.add_argument(
        "--report-md",
        type=Path,
        default=root / "artifacts/reports/multihopqa_corpus_build_report.md",
    )
    args = ap.parse_args()

    if not args.master_json.is_file():
        raise SystemExit(f"Missing {args.master_json}")
    if not args.evidence_eval_json.is_file():
        raise SystemExit(f"Missing {args.evidence_eval_json}")

    master = json.loads(args.master_json.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = list(master.get("questions") or [])

    corpus_rows, corpus_stats = build_corpus_rows(questions)
    corpus_keys = {r["source_page_chunk_key"] for r in corpus_rows}

    eval_wrap = json.loads(args.evidence_eval_json.read_text(encoding="utf-8"))
    items = list(eval_wrap.get("items") or [])
    eval_rows, gold_unit_rows, eval_malformed = flatten_eval_items(items)

    all_eval_gold_keys: list[str] = []
    for it in items:
        for k in it.get("gold_source_page_chunk_keys") or []:
            if k:
                all_eval_gold_keys.append(str(k))
    distinct_gold_keys = {k for k in all_eval_gold_keys if k}
    missing_set = {k for k in distinct_gold_keys if k not in corpus_keys}
    missing = sorted(missing_set)
    covered_distinct = len(distinct_gold_keys & corpus_keys)

    args.out_corpus.parent.mkdir(parents=True, exist_ok=True)
    args.out_eval.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)

    df_c = pandas.DataFrame(corpus_rows)
    df_c.to_parquet(args.out_corpus, index=False, engine="pyarrow", compression="zstd")

    df_e = pandas.DataFrame(eval_rows)
    df_e.to_parquet(args.out_eval, index=False, engine="pyarrow", compression="zstd")

    wrote_gold_units = True
    try:
        df_g = pandas.DataFrame(gold_unit_rows)
        df_g.to_parquet(args.out_gold_units, index=False, engine="pyarrow", compression="zstd")
    except Exception as e:
        wrote_gold_units = False
        gold_units_error = str(e)

    approx_corpus_tokens = int(df_c["approx_token_count"].sum()) if len(df_c) else 0

    year_dist: Counter[int] = Counter()
    ticker_dist: Counter[str] = Counter()
    for _, r in df_c.iterrows():
        py = r.get("parsed_year")
        if pandas.notna(py) and py is not None:
            year_dist[int(py)] += 1
        pt = r.get("parsed_ticker")
        if pt is not None and str(pt).strip():
            ticker_dist[str(pt)] += 1

    docrel_eval = Counter(str(r.get("document_relationship")) for _, r in df_e.iterrows())
    hop_eval = Counter(int(r["hop_count"]) if pandas.notna(r.get("hop_count")) else 0 for _, r in df_e.iterrows())

    git_info = git_capture(root)

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation": (
            "This step built corpus/eval artifacts only. No retrieval, vector indexing, model answering, "
            "or evaluation was run."
        ),
        "git_branch": git_info.get("branch"),
        "git_status_short": git_info.get("status_short"),
        "inputs": {
            "master_json": str(args.master_json),
            "evidence_eval_json": str(args.evidence_eval_json),
        },
        "outputs": {
            "chunks_full555_parquet": str(args.out_corpus),
            "evidence_eval_subset_parquet": str(args.out_eval),
            "evidence_eval_gold_units_parquet": str(args.out_gold_units) if wrote_gold_units else None,
        },
        "full555_question_count": len(questions),
        "unique_corpus_chunk_count": len(corpus_rows),
        "total_hop_evidence_occurrences": corpus_stats["total_hop_evidence_occurrences"],
        "skipped_hops_incomplete_file_page_chunk": corpus_stats["skipped_hops_incomplete_file_page_chunk"],
        "malformed_questions_no_hops": corpus_stats["malformed_questions_no_hops"],
        "keys_with_multiple_distinct_text_variants": corpus_stats["keys_with_multiple_distinct_text_variants"],
        "sum_extra_hop_hits_same_key": corpus_stats["sum_extra_hop_hits_same_key"],
        "sum_conflict_resolution_events": corpus_stats["sum_conflict_resolution_events"],
        "empty_chunk_text_rows_in_corpus": corpus_stats["empty_chunk_text_rows"],
        "eval_subset_question_count": len(eval_rows),
        "eval_malformed_question_rows": eval_malformed,
        "gold_evidence_unit_rows": len(gold_unit_rows),
        "eval_distinct_gold_keys": len(distinct_gold_keys),
        "eval_gold_keys_found_in_corpus": covered_distinct,
        "eval_gold_keys_missing_from_corpus": missing,
        "missing_gold_keys_count": len(missing),
        "approximate_corpus_token_count_sum": approx_corpus_tokens,
        "parsed_year_distribution_corpus": {str(k): v for k, v in sorted(year_dist.items())},
        "parsed_ticker_distribution_corpus": dict(ticker_dist.most_common()),
        "parsed_ticker_count_corpus_unique": len(ticker_dist),
        "document_relationship_distribution_eval": dict(docrel_eval),
        "hop_count_distribution_eval": dict(hop_eval),
    }
    if not wrote_gold_units:
        report["gold_units_parquet_error"] = gold_units_error  # type: ignore[name-defined]

    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# MultiHop corpus build report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        "",
        report["confirmation"],
        "",
        "## Paths",
        "",
        f"- Input master: `{args.master_json}`",
        f"- Input eval JSON: `{args.evidence_eval_json}`",
        f"- Output corpus: `{args.out_corpus}`",
        f"- Output eval table: `{args.out_eval}`",
        f"- Output gold units: `{args.out_gold_units}` ({'ok' if wrote_gold_units else 'failed'})",
        "",
        "## Counts",
        "",
        f"- Full 555 questions: **{report['full555_question_count']}**",
        f"- Unique corpus chunks: **{report['unique_corpus_chunk_count']}**",
        f"- Total hop occurrences (pre-dedup): **{report['total_hop_evidence_occurrences']}**",
        f"- Skipped hops (incomplete file/page/chunk): **{report['skipped_hops_incomplete_file_page_chunk']}**",
        f"- Extra hop hits after first per chunk key: **{report['sum_extra_hop_hits_same_key']}**",
        f"- Text conflict resolution events (longest kept): **{report['sum_conflict_resolution_events']}**",
        f"- Keys with multiple distinct text variants: **{report['keys_with_multiple_distinct_text_variants']}**",
        f"- Empty chunk_text rows: **{report['empty_chunk_text_rows_in_corpus']}**",
        f"- Malformed questions (no path_data hops): **{report['malformed_questions_no_hops']}**",
        f"- Eval subset rows: **{report['eval_subset_question_count']}**",
        f"- Gold unit rows: **{report['gold_evidence_unit_rows']}**",
        f"- Distinct eval gold keys: **{report['eval_distinct_gold_keys']}**",
        f"- Missing gold keys (not in corpus): **{report['missing_gold_keys_count']}**",
        f"- Approx corpus token sum: **{report['approximate_corpus_token_count_sum']}**",
        "",
    ]
    if missing:
        md.append("### Missing gold keys")
        md.extend(f"- `{k}`" for k in missing[:50])
        if len(missing) > 50:
            md.append(f"- … and {len(missing) - 50} more")
        md.append("")
    args.report_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({k: report[k] for k in report if k != "eval_gold_keys_missing_from_corpus"}, indent=2))
    if missing:
        print(json.dumps({"missing_gold_keys_sample": missing[:20], "missing_count": len(missing)}, indent=2))


if __name__ == "__main__":
    main()
