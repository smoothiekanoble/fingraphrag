#!/usr/bin/env python3
"""
Build an evidence-retrieval-ready subset from FinReflectKG-MultiHop QA.

Reads the imported master JSON and (if present) multihopqa_eval_subset.json.
Does not run retrieval, vector indexing, model answering, or evaluation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HOP_REL_RE = re.compile(r"^hop_(\d+)_rel$")
CAUSAL_SYN = re.compile(
    r"\b(may|might|could|would|likely|suggests?|implies?|therefore|thus|overall|"
    r"demonstrates?|reflects?|reveals?|highlights?)\b",
    re.I,
)


def _load_import_inspect_module(root: Path) -> Any:
    path = root / "scripts" / "import_inspect_multihopqa_benchmark.py"
    spec = importlib.util.spec_from_file_location("import_inspect_multihopqa_benchmark", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load helper module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_capture(cwd: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"branch": None, "status_short": None, "working_tree_clean": None}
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
    out["working_tree_clean"] = not (out.get("status_short") or "").strip()
    return out


def iter_hop_rels(path_data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(path_data, dict):
        return []
    keys = [k for k in path_data if HOP_REL_RE.match(str(k))]
    keys.sort(key=lambda k: int(HOP_REL_RE.match(str(k)).group(1)))  # type: ignore[union-attr]
    return [(k, path_data[k]) for k in keys if isinstance(path_data[k], dict)]


def extract_gold_evidence_units(q: dict[str, Any]) -> list[dict[str, Any]]:
    pd = q.get("path_data")
    if not isinstance(pd, dict):
        return []
    units: list[dict[str, Any]] = []
    for rel_key, hop in iter_hop_rels(pd):
        m = HOP_REL_RE.match(rel_key)
        hop_idx = int(m.group(1)) if m else 0
        sf = str(hop.get("source_file") or "")
        pg = str(hop.get("page_id") or "")
        ck = str(hop.get("chunk_id") or "")
        spk = f"{sf}::{pg}::{ck}" if sf and pg and ck else ""
        units.append(
            {
                "hop_index": hop_idx,
                "relationship_key": rel_key,
                "source_file": sf,
                "page_id": pg,
                "chunk_id": ck,
                "chunk_text": hop.get("chunk_text") if isinstance(hop.get("chunk_text"), str) else "",
                "source_page_chunk_key": spk,
            }
        )
    return units


def compute_risk_flags(
    q: dict[str, Any], units: list[dict[str, Any]], m: Any
) -> dict[str, bool]:
    qa = f"{q.get('question') or ''} {q.get('answer') or ''}"
    chunk_join = "\n".join((u.get("chunk_text") or "") for u in units)
    clen, alen = len(chunk_join), len(q.get("answer") or "")
    _, years, tickers = m.parsed_from_question(q)
    doc_rel = str(q.get("document_relationship") or "")

    keys = [u.get("source_page_chunk_key") for u in units if u.get("source_page_chunk_key")]
    dup = len(keys) != len(set(keys)) if keys else False

    missing_txt = any(not (str(u.get("chunk_text") or "").strip()) for u in units)

    multi_year = len(set(years)) > 1 if years else False
    cross_co = doc_rel == "inter_document_cross_company" or (len(set(tickers)) > 1 if tickers else False)

    causal = bool(CAUSAL_SYN.search(qa))
    overreach = False
    if clen > 200 and alen > clen * 2.2:
        overreach = True
    if alen > 2200:
        overreach = True

    return {
        "causal_or_synthetic_language": causal,
        "possible_answer_overreach": overreach,
        "multi_year": multi_year,
        "cross_company": cross_co,
        "missing_chunk_text": missing_txt,
        "duplicate_gold_chunks": dup,
    }


def is_malformed(q: dict[str, Any], units: list[dict[str, Any]]) -> bool:
    if not str(q.get("question") or "").strip():
        return True
    if not str(q.get("answer") or "").strip():
        return True
    if not isinstance(q.get("path_data"), dict):
        return True
    if not units:
        return True
    return False


def build_evidence_record(
    q: dict[str, Any],
    local_id: str,
    m: Any,
) -> dict[str, Any]:
    units = extract_gold_evidence_units(q)
    flags = compute_risk_flags(q, units, m)
    files, years, tickers = m.parsed_from_question(q)
    keys = [u["source_page_chunk_key"] for u in units if u.get("source_page_chunk_key")]
    rec = {
        "local_evidence_eval_id": local_id,
        "original_question_id": q.get("question_id"),
        "question": q.get("question"),
        "answer": q.get("answer"),
        "hop_count": q.get("hop_count"),
        "document_relationship": q.get("document_relationship"),
        "pattern": q.get("pattern"),
        "entities": q.get("entities"),
        "entity_types": q.get("entity_types"),
        "parsed_years": years,
        "parsed_tickers": tickers,
        "parsed_source_files": files,
        "gold_evidence_units": units,
        "gold_source_files": sorted({u["source_file"] for u in units if u.get("source_file")}),
        "gold_page_ids": sorted({u["page_id"] for u in units if u.get("page_id")}),
        "gold_chunk_ids": sorted({u["chunk_id"] for u in units if u.get("chunk_id")}),
        "gold_source_page_chunk_keys": keys,
        "num_gold_evidence_units": len(units),
        "source_dataset": "finreflectkg_multihopqa",
        "answer_style": "synthesis_allowed",
        "primary_eval_target": "evidence_retrieval",
        "needs_manual_review": True,
        "risk_flags": flags,
        "_malformed": is_malformed(q, units),
    }
    return rec


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--master-json",
        type=Path,
        default=root / "data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json",
    )
    ap.add_argument(
        "--prior-subset",
        type=Path,
        default=root / "artifacts/eval/multihopqa_eval_subset.json",
    )
    ap.add_argument("--fallback-total", type=int, default=40, help="If prior subset missing: total size (30-50).")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=root / "artifacts/eval/multihopqa_evidence_eval_subset.json",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=root / "artifacts/eval/multihopqa_evidence_eval_subset_review.csv",
    )
    ap.add_argument(
        "--report-json",
        type=Path,
        default=root / "artifacts/reports/multihopqa_evidence_eval_prep.json",
    )
    ap.add_argument(
        "--report-md",
        type=Path,
        default=root / "artifacts/reports/multihopqa_evidence_eval_prep.md",
    )
    args = ap.parse_args()

    ft = max(30, min(50, args.fallback_total))
    args.fallback_total = ft

    if not args.master_json.is_file():
        raise SystemExit(f"Missing master JSON: {args.master_json}. Run import_inspect_multihopqa_benchmark.py first.")

    m = _load_import_inspect_module(root)
    git_info = git_capture(root)

    master = json.loads(args.master_json.read_text(encoding="utf-8"))
    all_q: list[dict[str, Any]] = list(master.get("questions") or [])

    subset_source = "prior_file"
    chosen: list[dict[str, Any]] = []
    if args.prior_subset.is_file():
        wrap = json.loads(args.prior_subset.read_text(encoding="utf-8"))
        chosen = list(wrap.get("items") or [])
        if not chosen:
            subset_source = "prior_file_empty_fallback"
            n2, n3 = ft // 2, ft - ft // 2
            chosen, _ = m.select_balanced_subset(all_q, n2, n3)
    else:
        subset_source = "built_from_master"
        n2, n3 = ft // 2, ft - ft // 2
        chosen, _ = m.select_balanced_subset(all_q, n2, n3)

    records: list[dict[str, Any]] = []
    malformed_n = 0
    for i, q in enumerate(chosen, start=1):
        local_id = f"mh_ev_{i:03d}"
        rec = build_evidence_record(q, local_id, m)
        if rec.pop("_malformed", False):
            malformed_n += 1
        records.append(rec)

    payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "subset_source": subset_source,
            "prior_subset_path": str(args.prior_subset) if args.prior_subset.is_file() else None,
            "master_json_path": str(args.master_json),
            "item_count": len(records),
        },
        "items": records,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_fields = [
        "local_evidence_eval_id",
        "original_question_id",
        "question",
        "answer",
        "hop_count",
        "document_relationship",
        "pattern",
        "parsed_years",
        "parsed_tickers",
        "parsed_source_files",
        "num_gold_evidence_units",
        "risk_flags",
        "manual_keep",
        "manual_evidence_sufficient",
        "manual_notes",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for it in records:
            w.writerow(
                {
                    "local_evidence_eval_id": it.get("local_evidence_eval_id"),
                    "original_question_id": it.get("original_question_id"),
                    "question": it.get("question"),
                    "answer": it.get("answer"),
                    "hop_count": it.get("hop_count"),
                    "document_relationship": it.get("document_relationship"),
                    "pattern": it.get("pattern"),
                    "parsed_years": json.dumps(it.get("parsed_years")),
                    "parsed_tickers": json.dumps(it.get("parsed_tickers")),
                    "parsed_source_files": json.dumps(it.get("parsed_source_files")),
                    "num_gold_evidence_units": it.get("num_gold_evidence_units"),
                    "risk_flags": json.dumps(it.get("risk_flags"), ensure_ascii=False),
                    "manual_keep": "",
                    "manual_evidence_sufficient": "",
                    "manual_notes": "",
                }
            )

    hop_dist = Counter(int(r.get("hop_count") or 0) for r in records)
    docrel_dist = Counter(str(r.get("document_relationship") or "") for r in records)
    total_units = sum(int(r.get("num_gold_evidence_units") or 0) for r in records)
    dup_questions = sum(1 for r in records if r.get("risk_flags", {}).get("duplicate_gold_chunks"))
    causal_n = sum(1 for r in records if r.get("risk_flags", {}).get("causal_or_synthetic_language"))
    multiyear_n = sum(1 for r in records if r.get("risk_flags", {}).get("multi_year"))
    cross_n = sum(1 for r in records if r.get("risk_flags", {}).get("cross_company"))

    all_keys: list[str] = []
    dup_key_total = 0
    for r in records:
        ks = r.get("gold_source_page_chunk_keys") or []
        all_keys.extend(ks)
        if len(ks) != len(set(ks)):
            dup_key_total += len(ks) - len(set(ks))

    example_units = []
    for r in records[:3]:
        example_units.append(
            {
                "local_evidence_eval_id": r.get("local_evidence_eval_id"),
                "first_unit": (r.get("gold_evidence_units") or [{}])[0],
            }
        )

    report = {
        "generated_at_utc": payload["metadata"]["generated_at_utc"],
        "git_branch": git_info.get("branch"),
        "git_status_short": git_info.get("status_short"),
        "git_working_tree_clean": git_info.get("working_tree_clean"),
        "subset_source": subset_source,
        "input_master_question_count": len(all_q),
        "output_subset_size": len(records),
        "malformed_items": malformed_n,
        "hop_count_distribution": dict(hop_dist),
        "document_relationship_distribution": dict(docrel_dist),
        "total_gold_evidence_units": total_units,
        "questions_with_duplicate_gold_chunk_keys": dup_questions,
        "total_duplicate_key_occurrences_within_questions": dup_key_total,
        "questions_flagged_causal_or_synthetic_language": causal_n,
        "questions_flagged_multi_year": multiyear_n,
        "questions_flagged_cross_company": cross_n,
        "example_evidence_units": example_units,
        "interpretation_note": (
            "This benchmark preparation treats answer synthesis as allowed. Primary evaluation is evidence retrieval, "
            "not exact-match answer grading."
        ),
        "non_goals_confirmed": {
            "retrieval_built": False,
            "vector_indexes_built": False,
            "model_answer_generation": False,
            "evaluation_ran": False,
        },
    }
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# MultiHop evidence-eval subset preparation",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Git branch: `{report.get('git_branch')}`",
        f"- Git status (porcelain): `{report.get('git_status_short') or '(empty)'}`",
        "",
        "## Summary",
        "",
        f"- Input master questions: **{report['input_master_question_count']}**",
        f"- Output subset size: **{report['output_subset_size']}**",
        f"- Subset source: **{subset_source}**",
        f"- Malformed items (still listed): **{malformed_n}**",
        f"- Total gold evidence units: **{total_units}**",
        f"- Questions with duplicate gold chunk keys: **{dup_questions}**",
        f"- Duplicate key occurrences (within-question): **{dup_key_total}**",
        f"- Flagged causal/synthetic language: **{causal_n}**",
        f"- Flagged multi-year: **{multiyear_n}**",
        f"- Flagged cross-company: **{cross_n}**",
        "",
        "## Distributions",
        "",
        f"- hop_count: `{dict(hop_dist)}`",
        f"- document_relationship: `{dict(docrel_dist)}`",
        "",
        "## Interpretation",
        "",
        report["interpretation_note"],
        "",
        "## Non-goals",
        "",
        "No retrieval, vector indexes, model answering, or evaluation executed in this script.",
        "",
        "## Outputs",
        "",
        f"- `{args.out_json}`",
        f"- `{args.out_csv}`",
        f"- `{args.report_json}`",
        f"- `{args.report_md}`",
        "",
        "## Example evidence unit (first record, first hop)",
        "",
        "```json",
        json.dumps(example_units[0] if example_units else {}, indent=2),
        "```",
        "",
    ]
    args.report_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
