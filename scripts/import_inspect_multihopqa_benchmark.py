#!/usr/bin/env python3
"""
Download, inspect, and subset the public FinReflectKG-MultiHop QA benchmark.

No retrieval, vector indexes, LLM answering, or evaluation.

Default output locations are under gitignored paths (data/raw/, artifacts/).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


duckdb = _require("duckdb")

DEFAULT_URL = (
    "https://raw.githubusercontent.com/finreflectkg/finreflectkg-multihopqa/main/final_master_dataset.json"
)
LICENSE_URL = "https://raw.githubusercontent.com/finreflectkg/finreflectkg-multihopqa/main/LICENSE"

REQUIRED_TOP_FIELDS = (
    "question",
    "answer",
    "pattern",
    "entities",
    "entity_types",
    "hop_count",
    "document_relationship",
    "path_data",
)
HOP_REL_RE = re.compile(r"^hop_(\d+)_rel$")
SOURCE_FILE_RE = re.compile(r"^(.+?)_10[kK]_(\d{4})\.pdf$", re.I)
SUBSET_SEED = 42


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def git_capture(cwd: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"branch": None, "status_short": None, "error": None}
    try:
        out["branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        out["error"] = f"branch: {e}"
    try:
        out["status_short"] = subprocess.check_output(
            ["git", "status", "--short"], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        out["error"] = (out.get("error") or "") + f"; status: {e}"
    out["working_tree_clean"] = not (out.get("status_short") or "").strip()
    return out


def download(url: str, dest: Path, force: bool) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        return {"status": "reused_existing", "path": str(dest), "bytes": dest.stat().st_size}
    req = urllib.request.Request(url, headers={"User-Agent": "CSCE689-multihopqa-import/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except urllib.error.URLError as e:
        raise SystemExit(f"Download failed from {url}: {e}") from e
    dest.write_bytes(data)
    return {"status": "downloaded", "path": str(dest), "bytes": len(data)}


def try_fetch_license_status() -> dict[str, Any]:
    req = urllib.request.Request(LICENSE_URL, headers={"User-Agent": "CSCE689-multihopqa-import/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace").strip()
        if text and len(text) > 20:
            return {"license_status": "found_remote_file", "license_url": LICENSE_URL, "preview": text[:500]}
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"license_status": "not_specified_in_repo", "license_url": LICENSE_URL, "note": "404 on LICENSE"}
    except Exception as e:
        return {"license_status": "not_specified_in_repo", "note": f"LICENSE fetch error: {e}"}
    return {"license_status": "not_specified_in_repo"}


def recursive_collect_key_names(obj: Any, names: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            names.add(k)
            recursive_collect_key_names(v, names)
    elif isinstance(obj, list):
        for x in obj:
            recursive_collect_key_names(x, names)


def iter_hop_rels(path_data: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(path_data, dict):
        return []
    keys = [k for k in path_data if HOP_REL_RE.match(k)]
    keys.sort(key=lambda k: int(HOP_REL_RE.match(k).group(1)))  # type: ignore[union-attr]
    return [path_data[k] for k in keys if isinstance(path_data[k], dict)]


def parse_source_file(fn: str) -> tuple[str | None, int | None]:
    if not fn:
        return None, None
    m = SOURCE_FILE_RE.match(fn.strip())
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def parsed_from_question(q: dict[str, Any]) -> tuple[list[str], list[int], list[str]]:
    files: list[str] = []
    years: list[int] = []
    tickers: list[str] = []
    pd = q.get("path_data")
    if not isinstance(pd, dict):
        return [], [], []
    for hop in iter_hop_rels(pd):
        sf = hop.get("source_file")
        if isinstance(sf, str) and sf:
            files.append(sf)
            t, y = parse_source_file(sf)
            if t:
                tickers.append(t)
            if y:
                years.append(y)
    return sorted(set(files)), sorted(set(years)), sorted(set(tickers))


def year_stats(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Years parsed from hop source_file names like TICKER_10k_2024.pdf."""
    only_2024 = 0
    any_non_2024 = 0
    has_2022 = has_2023 = has_2024 = False
    for q in questions:
        files, years, _ = parsed_from_question(q)
        if not files or not years:
            continue
        if all(y == 2024 for y in years):
            only_2024 += 1
        if any(y != 2024 for y in years):
            any_non_2024 += 1
        if any(y == 2022 for y in years):
            has_2022 = True
        if any(y == 2023 for y in years):
            has_2023 = True
        if any(y == 2024 for y in years):
            has_2024 = True
    return {
        "questions_all_hop_filenames_parse_to_year_2024_only": only_2024,
        "questions_with_any_non_2024_hop_filename_year": any_non_2024,
        "years_present_in_filenames": {
            "2022": has_2022,
            "2023": has_2023,
            "2024": has_2024,
        },
    }


def load_slice_source_files(chunks_parquet: Path) -> set[str] | None:
    if not chunks_parquet.is_file():
        return None
    conn = duckdb.connect()
    rows = conn.execute(
        f"SELECT DISTINCT source_file FROM read_parquet('{sql_path(chunks_parquet)}')"
    ).fetchall()
    return {str(r[0]) for r in rows if r[0]}


def slice_overlap_stats(questions: list[dict[str, Any]], slice_files: set[str] | None) -> dict[str, Any]:
    if slice_files is None:
        return {"chunks_2024_parquet_present": False}
    all_in = 0
    any_in = 0
    for q in questions:
        files, _, _ = parsed_from_question(q)
        if not files:
            continue
        if all(f in slice_files for f in files):
            all_in += 1
        if any(f in slice_files for f in files):
            any_in += 1
    return {
        "chunks_2024_parquet_present": True,
        "questions_all_hop_source_files_in_2024_slice": all_in,
        "questions_any_hop_source_file_in_2024_slice": any_in,
    }


def id_linking_scan(questions: list[dict[str, Any]]) -> dict[str, Any]:
    names: set[str] = set()
    for q in questions[:50]:
        recursive_collect_key_names(q, names)
    full_names: set[str] = set()
    for q in questions:
        recursive_collect_key_names(q, full_names)
    return {
        "triplet_id_present_anywhere_in_dataset": "triplet_id" in full_names,
        "edge_id_present_anywhere_in_dataset": "edge_id" in full_names,
        "chunk_key_present_anywhere_in_dataset": "chunk_key" in full_names,
        "linking_note": (
            "Direct triplet_id/edge_id/chunk_key alignment to FinReflectKG row IDs is not available in this JSON "
            "when those fields are absent; join or verification against the 2024 slice (if used) would require "
            "fuzzy/schema matching on entities, pattern, source_file, page_id, chunk_id, and chunk_text."
            if "triplet_id" not in full_names
            else "triplet_id appears in dataset; inspect per-question structure for join feasibility."
        ),
    }


def field_presence(questions: list[dict[str, Any]]) -> dict[str, Any]:
    if not questions:
        return {}
    key_sets = [set(q.keys()) for q in questions]
    intersection = set.intersection(*key_sets)
    union = set.union(*key_sets)
    missing_from_some = sorted(union - intersection)
    hop_field_sets: list[set[str]] = []
    for q in questions:
        for hop in iter_hop_rels(q.get("path_data") or {}):
            hop_field_sets.append(set(hop.keys()))
    hop_inter = set.intersection(*hop_field_sets) if hop_field_sets else set()
    hop_union = set.union(*hop_field_sets) if hop_field_sets else set()
    req_ok = {k: k in intersection for k in REQUIRED_TOP_FIELDS}
    hop_evidence = {
        "chunk_text_all_hops": "chunk_text" in hop_inter,
        "source_file_all_hops": "source_file" in hop_inter,
        "page_id_all_hops": "page_id" in hop_inter,
        "chunk_id_all_hops": "chunk_id" in hop_inter,
        "hop_union_fields": sorted(hop_union),
    }
    return {
        "top_level_intersection": sorted(intersection),
        "top_level_missing_from_any_question": missing_from_some,
        "required_top_level_present_in_every_question": req_ok,
        "hop_rel_fields_intersection": sorted(hop_inter),
        "hop_rel_fields_union": sorted(hop_union - hop_inter),
        "hop_evidence_flags": hop_evidence,
    }


def allocate_subset_quotas(
    pool: list[dict[str, Any]], n_target: int, rel_order: tuple[str, ...]
) -> dict[str, int]:
    counts = Counter(str(q.get("document_relationship") or "unknown") for q in pool)
    rels = [r for r in rel_order if counts.get(r, 0) > 0]
    if not rels:
        return {}
    total_avail = sum(counts[r] for r in rels)
    n_target = min(n_target, total_avail)
    quotas = {r: 0 for r in rel_order}
    assigned = 0
    for r in rels:
        share = counts[r] / total_avail
        take = min(counts[r], max(0, int(round(n_target * share))))
        quotas[r] = take
        assigned += take
    deficit = n_target - assigned
    idx = 0
    max_iter = max(500, n_target * 20)
    while deficit != 0 and idx < max_iter:
        r = rels[idx % len(rels)]
        if deficit > 0:
            if quotas[r] < counts[r]:
                quotas[r] += 1
                deficit -= 1
        else:
            if quotas[r] > 0:
                quotas[r] -= 1
                deficit += 1
        idx += 1
    return quotas


def select_balanced_subset(questions: list[dict[str, Any]], n2: int, n3: int) -> tuple[list[dict[str, Any]], str]:
    rel_order = ("intra_document", "inter_document_same_company", "inter_document_cross_company")
    pool2 = [q for q in questions if int(q.get("hop_count") or 0) == 2]
    pool3 = [q for q in questions if int(q.get("hop_count") or 0) == 3]
    pool2.sort(key=lambda q: (str(q.get("document_relationship")), str(q.get("pattern")), int(q.get("question_id", 0))))
    pool3.sort(key=lambda q: (str(q.get("document_relationship")), str(q.get("pattern")), int(q.get("question_id", 0))))

    def pick_from_pool(pool: list[dict[str, Any]], n_target: int) -> list[dict[str, Any]]:
        if n_target <= 0 or not pool:
            return []
        by_rel: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in pool:
            by_rel[str(q.get("document_relationship") or "unknown")].append(q)
        quotas = allocate_subset_quotas(pool, n_target, rel_order)
        chosen: list[dict[str, Any]] = []
        chosen_ids: set[Any] = set()
        used_patterns: Counter[str] = Counter()
        used_tickers: Counter[str] = Counter()

        def score_pick(q: dict[str, Any]) -> tuple:
            _, _, tks = parsed_from_question(q)
            t0 = tks[0] if tks else ""
            return (used_patterns[str(q.get("pattern") or "")], used_tickers[t0], int(q.get("question_id", 0)))

        for rel in rel_order:
            need = quotas.get(rel, 0)
            bucket = by_rel.get(rel, [])[:]
            picked = 0
            while picked < need and bucket:
                bucket.sort(key=score_pick)
                q = bucket.pop(0)
                qid = q.get("question_id")
                if qid in chosen_ids:
                    continue
                chosen.append(q)
                chosen_ids.add(qid)
                used_patterns[str(q.get("pattern") or "")] += 1
                _, _, tks = parsed_from_question(q)
                if tks:
                    used_tickers[tks[0]] += 1
                picked += 1
        remainder = [q for q in pool if q.get("question_id") not in chosen_ids]
        remainder.sort(
            key=lambda q: (
                int(q.get("question_id", 0)),
                str(q.get("pattern")),
                hash((q.get("question_id"), len(pool), SUBSET_SEED)),
            )
        )
        for q in remainder:
            if len(chosen) >= n_target:
                break
            qid = q.get("question_id")
            if qid not in chosen_ids:
                chosen.append(q)
                chosen_ids.add(qid)
        chosen.sort(key=lambda q: int(q.get("question_id", 0)))
        return chosen[:n_target]

    s2 = pick_from_pool(pool2, n2)
    s3 = pick_from_pool(pool3, n3)
    combined = s2 + s3
    combined.sort(key=lambda q: (int(q.get("hop_count", 0)), int(q.get("question_id", 0))))
    note = ""
    if len(s2) < n2:
        note += f"2-hop: requested {n2}, got {len(s2)} (pool size {len(pool2)}). "
    if len(s3) < n3:
        note += f"3-hop: requested {n3}, got {len(s3)} (pool size {len(pool3)}). "
    if not note:
        note = f"Selected {len(s2)} two-hop and {len(s3)} three-hop items (target {n2}/{n3})."
    return combined, note.strip()


def build_subset_records(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, q in enumerate(chosen, start=1):
        files, years, tickers = parsed_from_question(q)
        rec = dict(q)
        rec["local_eval_id"] = f"mh_eval_{i:03d}"
        rec["original_question_id"] = q.get("question_id")
        rec["parsed_years"] = years
        rec["parsed_tickers"] = tickers
        rec["parsed_source_files"] = files
        rec["source_dataset"] = "finreflectkg_multihopqa"
        rec["needs_manual_review"] = True
        out.append(rec)
    return out


def examples_by_hop(questions: list[dict[str, Any]], n: int) -> dict[str, list[dict[str, Any]]]:
    ex2, ex3 = [], []
    for q in sorted(questions, key=lambda x: int(x.get("question_id", 0))):
        hc = int(q.get("hop_count") or 0)
        if hc == 2 and len(ex2) < n:
            ex2.append({"question_id": q.get("question_id"), "question": q.get("question")[:240]})
        elif hc == 3 and len(ex3) < n:
            ex3.append({"question_id": q.get("question_id"), "question": q.get("question")[:240]})
        if len(ex2) >= n and len(ex3) >= n:
            break
    return {"two_hop": ex2, "three_hop": ex3}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=root / "data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json",
    )
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument(
        "--chunks-2024",
        type=Path,
        default=root / "data/processed/finreflectkg_2024/chunks_2024.parquet",
    )
    ap.add_argument(
        "--edges-2024",
        type=Path,
        default=root / "data/processed/finreflectkg_2024/edges_2024.parquet",
    )
    ap.add_argument(
        "--subset-json",
        type=Path,
        default=root / "artifacts/eval/multihopqa_eval_subset.json",
    )
    ap.add_argument(
        "--subset-csv",
        type=Path,
        default=root / "artifacts/eval/multihopqa_eval_subset_review.csv",
    )
    ap.add_argument(
        "--report-json",
        type=Path,
        default=root / "artifacts/reports/multihopqa_reference_inspection.json",
    )
    ap.add_argument(
        "--report-md",
        type=Path,
        default=root / "artifacts/reports/multihopqa_reference_inspection.md",
    )
    args = ap.parse_args()

    git_before = git_capture(root)

    dl = download(args.url, args.out_json, args.force_download)
    raw_text = args.out_json.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Invalid JSON in {args.out_json}: {e}") from e

    meta = data.get("metadata") or {}
    questions: list[dict[str, Any]] = list(data.get("questions") or [])
    n_meta = meta.get("total_questions")
    n_act = len(questions)
    file_size = args.out_json.stat().st_size

    top_keys = sorted(data.keys())
    hop_dist = Counter(int(q.get("hop_count") or 0) for q in questions)
    docrel_dist = Counter(str(q.get("document_relationship") or "") for q in questions)
    patterns = Counter(str(q.get("pattern") or "") for q in questions)
    source_files_all: set[str] = set()
    tickers_all: set[str] = set()
    years_all: set[int] = set()
    for q in questions:
        files, years, tickers = parsed_from_question(q)
        source_files_all.update(files)
        tickers_all.update(tickers)
        years_all.update(years)

    field_rep = field_presence(questions)
    ystats = year_stats(questions)
    slice_files = load_slice_source_files(args.chunks_2024)
    overlap = slice_overlap_stats(questions, slice_files)
    id_scan = id_linking_scan(questions)
    pd0 = questions[0].get("path_data") if questions else {}
    path_skeleton = {
        "hop_rel_keys_in_first_question": [k for k in (pd0 or {}) if HOP_REL_RE.match(str(k))],
        "other_path_data_keys_sample": sorted(
            [k for k in (pd0 or {}) if not HOP_REL_RE.match(str(k))]
        )[:20],
    }
    lic = try_fetch_license_status()
    lic["finreflectkg_base_note"] = (
        "Upstream FinReflectKG (domyn/FinReflectKG) is CC-BY-NC-4.0; MultiHop QA repo license is separate "
        "and must be respected per license_status above."
    )

    chosen, subset_note = select_balanced_subset(questions, 25, 25)
    subset_wrapped = {
        "metadata": {
            "source": "finreflectkg_multihopqa",
            "subset_seed_logic": f"deterministic sort + quota allocation (script constant SUBSET_SEED={SUBSET_SEED} for future PRNG if extended)",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "subset_selection_note": subset_note,
            "item_count": len(chosen),
        },
        "items": build_subset_records(chosen),
    }

    args.subset_json.parent.mkdir(parents=True, exist_ok=True)
    args.subset_csv.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)

    args.subset_json.write_text(json.dumps(subset_wrapped, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_cols = [
        "local_eval_id",
        "original_question_id",
        "question",
        "answer",
        "hop_count",
        "document_relationship",
        "pattern",
        "parsed_years",
        "parsed_tickers",
        "parsed_source_files",
        "manual_keep",
        "manual_answer_supported",
        "manual_notes",
    ]
    with args.subset_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for it in subset_wrapped["items"]:
            row = {
                "local_eval_id": it.get("local_eval_id"),
                "original_question_id": it.get("original_question_id"),
                "question": it.get("question"),
                "answer": it.get("answer"),
                "hop_count": it.get("hop_count"),
                "document_relationship": it.get("document_relationship"),
                "pattern": it.get("pattern"),
                "parsed_years": json.dumps(it.get("parsed_years")),
                "parsed_tickers": json.dumps(it.get("parsed_tickers")),
                "parsed_source_files": json.dumps(it.get("parsed_source_files")),
                "manual_keep": "",
                "manual_answer_supported": "",
                "manual_notes": "",
            }
            w.writerow(row)

    inspection = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "download": {"url": args.url, **dl},
        "git_before_run": git_before,
        "basic": {
            "top_level_keys": top_keys,
            "metadata_total_questions": n_meta,
            "actual_len_questions": n_act,
            "file_size_bytes": file_size,
            "metadata_matches_len": n_meta == n_act if n_meta is not None else None,
            "metadata_fields": sorted(meta.keys()) if isinstance(meta, dict) else [],
        },
        "schema": field_rep,
        "path_data_nested_shape": {
            "description": "path_data contains start_node, end_node, optional intermediate nodes, and hop_k_rel dicts with chunk_text, source_file, page_id, chunk_id.",
            "first_question_example": path_skeleton,
        },
        "distributions": {
            "hop_count": dict(hop_dist),
            "document_relationship": dict(docrel_dist),
            "pattern_top_30": patterns.most_common(30),
        },
        "coverage": {
            "distinct_source_files": len(source_files_all),
            "distinct_parsed_tickers": len(tickers_all),
            "distinct_parsed_years": sorted(years_all),
            "parsed_year_histogram": {
                str(y): sum(1 for q in questions if y in parsed_from_question(q)[1]) for y in sorted(years_all)
            },
        },
        "examples": examples_by_hop(questions, 5),
        "license": lic,
        "compatibility_2024_slice": {
            "chunks_parquet_path": str(args.chunks_2024),
            "chunks_parquet_exists": args.chunks_2024.is_file(),
            "edges_parquet_path": str(args.edges_2024),
            "edges_parquet_exists": args.edges_2024.is_file(),
            **ystats,
            **overlap,
            **id_scan,
        },
        "subset": {
            "target_2hop": 25,
            "target_3hop": 25,
            "selected_total": len(chosen),
            "selected_hop_distribution": dict(Counter(int(q.get("hop_count") or 0) for q in chosen)),
            "selected_document_relationship": dict(Counter(str(q.get("document_relationship")) for q in chosen)),
            "subset_note": subset_note,
            "subset_example_questions": [{"id": q.get("question_id"), "q": (q.get("question") or "")[:200]} for q in chosen[:8]],
        },
        "recommendation": (
            "Use FinReflectKG-MultiHop as the primary benchmark; keep the custom 2024 all-company FinReflectKG slice "
            "as a supporting/extension artifact."
        ),
    }

    args.report_json.write_text(json.dumps(inspection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# FinReflectKG-MultiHop QA — reference inspection",
        "",
        f"- Generated (UTC): `{inspection['generated_at_utc']}`",
        f"- Download: `{args.url}` → `{args.out_json}` ({dl.get('status')}, {dl.get('bytes')} bytes)",
        f"- Git branch (at run): `{git_before.get('branch')}`",
        f"- Git working tree clean: **{git_before.get('working_tree_clean')}**",
        "- Git status (porcelain):",
        "",
        "```text",
        (git_before.get("status_short") or "(empty)").replace("\r\n", "\n"),
        "```",
        "",
        "",
        "## Basic counts",
        "",
        f"- Top-level keys: {', '.join(top_keys)}",
        f"- `metadata.total_questions`: **{n_meta}**",
        f"- `len(questions)`: **{n_act}**",
        f"- Match: **{inspection['basic']['metadata_matches_len']}**",
        f"- File size: **{file_size}** bytes",
        "",
        "## Schema highlights",
        "",
        f"- Required fields present in every question: `{field_rep.get('required_top_level_present_in_every_question')}`",
        f"- Hop evidence fields (all hops): `{field_rep.get('hop_evidence_flags')}`",
        "- triplet_id / edge_id / chunk_key present anywhere in dataset: "
        f"**{id_scan.get('triplet_id_present_anywhere_in_dataset')}** / "
        f"**{id_scan.get('edge_id_present_anywhere_in_dataset')}** / "
        f"**{id_scan.get('chunk_key_present_anywhere_in_dataset')}**",
        "",
        "## Distributions",
        "",
        f"- hop_count: `{dict(hop_dist)}`",
        f"- document_relationship: `{dict(docrel_dist)}`",
        "",
        "### Top patterns (up to 30)",
        "",
    ]
    for pat, cnt in patterns.most_common(30):
        md_lines.append(f"- `{cnt}` — {pat[:120]}{'…' if len(pat) > 120 else ''}")
    ex = inspection.get("examples") or {}
    md_lines.extend(["", "## Example questions (full dataset)", "", "### Five 2-hop examples", ""])
    for row in ex.get("two_hop") or []:
        md_lines.append(f"- Q{row.get('question_id')}: {row.get('question')}")
    md_lines.extend(["", "### Five 3-hop examples", ""])
    for row in ex.get("three_hop") or []:
        md_lines.append(f"- Q{row.get('question_id')}: {row.get('question')}")
    md_lines.extend(
        [
            "",
            "## Year / ticker / files",
            "",
            f"- Distinct source_files: **{len(source_files_all)}**",
            f"- Distinct parsed tickers: **{len(tickers_all)}**",
            f"- Parsed years: **{sorted(years_all)}**",
            f"- Questions where every hop filename parses to 2024 only: **{ystats['questions_all_hop_filenames_parse_to_year_2024_only']}**",
            f"- Questions with any hop filename year not 2024: **{ystats['questions_with_any_non_2024_hop_filename_year']}**",
            "",
            "## License",
            "",
            f"- **{lic.get('license_status')}**",
            "",
            "## 2024 slice compatibility (optional)",
            "",
            json.dumps(overlap, indent=2),
            "",
            "## Balanced subset",
            "",
            f"- Written: `{args.subset_json}` and `{args.subset_csv}`",
            f"- Count: **{len(chosen)}** — {subset_note}",
            "",
            "### Sample selected questions",
            "",
        ]
    )
    for row in inspection["subset"]["subset_example_questions"]:
        md_lines.append(f"- Q{row['id']}: {row['q']}")
    md_lines.extend(
        [
            "",
            "## Recommendation",
            "",
            inspection["recommendation"],
            "",
        ]
    )
    args.report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"wrote": [str(args.out_json), str(args.subset_json), str(args.subset_csv), str(args.report_json), str(args.report_md)]}, indent=2))


if __name__ == "__main__":
    main()
