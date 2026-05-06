#!/usr/bin/env python3
"""
Audit candidate path pools for eval design (no question generation, no retrieval, no LLM).

Reads parquet pools and optional FinReflectKG-MultiHop JSON for schema comparison.
Does not modify or delete candidate path parquets.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


duckdb = _require("duckdb")
pandas = _require("pandas")


USEFUL_REL_SUBSTRINGS = (
    "depends_on",
    "subject_to",
    "negatively_impacts",
    "impacted_by",
    "complies_with",
    "regulates",
    "partners_with",
    "competes_with",
    "invests_in",
    "has_stake_in",
    "operates_in",
    "supply",
)


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def fetch_all(conn: Any, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [{cols[i]: row[i] for i in range(len(cols))} for row in cur.fetchall()]


def fetch_one(conn: Any, sql: str, params: list[Any] | None = None) -> Any:
    rows = conn.execute(sql, params or []).fetchall()
    return rows[0][0] if rows else None


def classify_pattern(pattern: str | None) -> str:
    if not pattern:
        return "maybe_useful"
    p = pattern.lower()
    noisy_hit = (
        "discloses" in p
        or re.search(r"(^|\|)face(\||$)", p)
        or "increase" in p
        or "introduces" in p
        or re.search(r"(^|\|)us(\||$)", p)
    )
    useful_hit = any(u in p for u in USEFUL_REL_SUBSTRINGS)
    if useful_hit and not noisy_hit:
        return "likely_useful"
    if noisy_hit and not useful_hit:
        return "likely_noisy"
    if noisy_hit and useful_hit:
        return "maybe_useful"
    return "maybe_useful"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Audit candidate paths 2024")
    ap.add_argument(
        "--paths-2hop",
        default="data/processed/finreflectkg_2024/candidate_paths_2hop.parquet",
    )
    ap.add_argument(
        "--paths-3hop",
        default="data/processed/finreflectkg_2024/candidate_paths_3hop_sample.parquet",
    )
    ap.add_argument(
        "--chunks",
        default="data/processed/finreflectkg_2024/chunks_2024.parquet",
    )
    ap.add_argument(
        "--multihop-json",
        default="data/raw/external_benchmarks/finreflectkg_multihop/final_master_dataset.json",
    )
    ap.add_argument(
        "--out-json",
        default="artifacts/reports/candidate_path_quality_audit.json",
    )
    ap.add_argument(
        "--out-md",
        default="artifacts/reports/candidate_path_quality_audit.md",
    )
    ap.add_argument(
        "--out-csv",
        default="artifacts/reports/candidate_path_review_sample.csv",
    )
    ap.add_argument(
        "--out-schema",
        default="artifacts/reports/proposed_eval_question_schema.json",
    )
    return ap.parse_args()


def inspect_multihop(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        root = json.load(f)
    qs = root.get("questions") or []
    ex = qs[0] if qs else {}
    pd = ex.get("path_data") or {}
    hop_keys = []
    if isinstance(pd, dict):
        for k in sorted(pd.keys()):
            if k.startswith("hop_") and k.endswith("_rel"):
                hop_keys.append(k)
    q_keys = sorted(ex.keys()) if isinstance(ex, dict) else []
    hop0 = pd.get("hop_1_rel") if isinstance(pd, dict) else None
    hop_cols = sorted(hop0.keys()) if isinstance(hop0, dict) else []
    missing_for_us = {
        "triplet_id": "not present in per-hop objects (inspected first question)",
        "edge_id": "not present",
        "chunk_key": "not present (only source_file/page_id/chunk_id)",
        "ticker": "not at hop level (derivable from source_file prefix)",
        "year": "not at hop level (derivable from source_file / filing name)",
    }
    return {
        "path": str(path.resolve()),
        "num_questions": len(qs),
        "metadata_keys": sorted(root.get("metadata", {}).keys()),
        "question_object_keys": q_keys,
        "path_data_keys_example": sorted(pd.keys()) if isinstance(pd, dict) else [],
        "hop_rel_keys_observed": hop_keys,
        "hop_rel_field_names": hop_cols,
        "comparison_to_our_paths": {
            "multihop_has": [
                "question_id",
                "question",
                "answer",
                "pattern",
                "entities",
                "entity_types",
                "hop_count",
                "document_relationship",
                "path_data with hop-level chunk_text/source_file/page_id/chunk_id",
            ],
            "our_parquet_adds": [
                "triplet_id_1..3",
                "edge_id_1..3",
                "chunk_key_1..3",
                "ticker_e1..3",
                "year_e1..3",
                "relationship_pattern (pipe rels)",
                "path_scope (intra_source_file / intra_ticker / cross_ticker)",
                "explicit KG join keys to FinReflectKG rows",
            ],
            "gaps_in_multihop_relative_to_our_audit": missing_for_us,
        },
    }


def proposed_eval_schema() -> dict[str, Any]:
    return {
        "schema_version": "0.1",
        "purpose": "Local multi-hop financial QA with KG provenance and 10-K chunk alignment (2024 slice); "
        "inspired by FinReflectKG-MultiHop JSON shape, extended for FinReflectKG row IDs.",
        "design_notes": [
            "Direct triplets carry provenance; composed paths are audited for QA suitability separately.",
            "Questions are not generated by this artifact—only the record shape for future curation.",
        ],
        "records": {
            "eval_question_stub": {
                "question_id": "string, stable UUID or hierarchical id",
                "hop_count": "integer 2 or 3",
                "question": "string (to be written after human/LLM curation—omit in stub)",
                "gold_answer": "string (to be written after curation—omit in stub)",
                "relationship_pattern": "string e.g. rel_1|rel_2|rel_3",
                "path_scope": "intra_source_file | intra_ticker | cross_ticker",
                "document_relationship": "optional alias aligning to MultiHop: intra_document | inter_document_same_company | inter_document_cross_company",
                "entities": "object: named slots for anchor entities (compatible with MultiHop style)",
                "entity_types": "object: types per slot",
                "pattern": "optional human-readable type chain (MultiHop-style) alongside relationship_pattern",
                "provenance": {
                    "ticker_primary": "string (e.g. filing ticker for bucketing)",
                    "tickers_involved": "array of strings",
                    "year": "integer (filing year, 2024 for current slice)",
                    "source_files": "array of strings",
                    "triplet_ids": "array of strings (ordered by hop)",
                    "edge_ids": "array of strings (ordered by hop)",
                    "chunk_keys": "array of strings (ordered by hop)",
                    "hops": [
                        {
                            "hop_index": 1,
                            "source_node": "string",
                            "relationship": "string",
                            "target_node": "string",
                            "triplet_id": "string",
                            "edge_id": "string",
                            "chunk_key": "string",
                            "source_file": "string",
                            "page_id": "string",
                            "chunk_id": "string",
                            "chunk_text_excerpt": "optional string for review",
                        }
                    ],
                },
                "quality_flags": "object: audit labels (pattern bucket, disclose usage, etc.)",
                "manual_review": {
                    "path_ok_for_qa": "boolean | null",
                    "notes": "string",
                    "reviewer": "string",
                    "date": "string",
                },
            }
        },
        "multihop_alignment": "Borrow question_id, question, answer, pattern, entities, entity_types, hop_count, "
        "document_relationship, path_data chunk fields; add triplet_id, edge_id, chunk_key, ticker/year arrays.",
    }


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    p2 = (root / args.paths_2hop).resolve()
    p3 = (root / args.paths_3hop).resolve()
    ch = (root / args.chunks).resolve()
    mh = (root / args.multihop_json).resolve()
    out_json = (root / args.out_json).resolve()
    out_md = (root / args.out_md).resolve()
    out_csv = (root / args.out_csv).resolve()
    out_schema = (root / args.out_schema).resolve()
    for d in (out_json.parent, out_md.parent, out_csv.parent, out_schema.parent):
        d.mkdir(parents=True, exist_ok=True)

    if not p2.is_file():
        raise SystemExit(f"Missing 2-hop parquet: {p2}")
    if not ch.is_file():
        raise SystemExit(f"Missing chunks parquet: {ch}")

    p2s = sql_path(p2)
    chs = sql_path(ch)
    p3_exists = p3.is_file()
    p3s = sql_path(p3) if p3_exists else ""

    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA enable_progress_bar=false")

    n_2 = int(fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(p2)]))
    n_3 = int(fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(p3)])) if p3_exists else 0

    utickers = int(
        fetch_one(
            conn,
            f"""
            SELECT COUNT(DISTINCT t) FROM (
                SELECT ticker_e1 AS t FROM read_parquet('{p2s}') WHERE ticker_e1 IS NOT NULL
                UNION
                SELECT ticker_e2 FROM read_parquet('{p2s}') WHERE ticker_e2 IS NOT NULL
            ) u
            """,
        )
    )
    ufiles = int(
        fetch_one(
            conn,
            f"""
            SELECT COUNT(DISTINCT s) FROM (
                SELECT source_file_e1 AS s FROM read_parquet('{p2s}') WHERE source_file_e1 IS NOT NULL
                UNION
                SELECT source_file_e2 FROM read_parquet('{p2s}') WHERE source_file_e2 IS NOT NULL
            ) u
            """,
        )
    )
    uchunks = int(
        fetch_one(
            conn,
            f"""
            SELECT COUNT(DISTINCT c) FROM (
                SELECT chunk_key_1 AS c FROM read_parquet('{p2s}') WHERE chunk_key_1 IS NOT NULL
                UNION
                SELECT chunk_key_2 FROM read_parquet('{p2s}') WHERE chunk_key_2 IS NOT NULL
            ) u
            """,
        )
    )
    upatterns = int(
        fetch_one(
            conn,
            f"SELECT COUNT(DISTINCT relationship_pattern) FROM read_parquet('{p2s}')",
        )
    )

    if p3_exists and n_3 > 0:
        hop_dist = fetch_all(
            conn,
            f"""
            SELECT hop_count, SUM(cnt)::BIGINT AS n
            FROM (
                SELECT hop_count, COUNT(*)::BIGINT AS cnt
                FROM read_parquet('{p2s}')
                GROUP BY hop_count
                UNION ALL
                SELECT hop_count, COUNT(*)::BIGINT AS cnt
                FROM read_parquet('{p3s}')
                GROUP BY hop_count
            ) x
            GROUP BY hop_count
            ORDER BY hop_count
            """,
        )
    else:
        hop_dist = fetch_all(
            conn,
            f"SELECT hop_count, COUNT(*)::BIGINT AS n FROM read_parquet('{p2s}') GROUP BY 1 ORDER BY 1",
        )
    scope_dist = fetch_all(
        conn,
        f"SELECT path_scope, COUNT(*)::BIGINT AS n FROM read_parquet('{p2s}') GROUP BY 1 ORDER BY n DESC",
    )

    patterns_by_freq = fetch_all(
        conn,
        f"""
        SELECT relationship_pattern, COUNT(*)::BIGINT AS path_count
        FROM read_parquet('{p2s}')
        GROUP BY 1
        ORDER BY path_count DESC
        LIMIT 50
        """,
    )

    patterns_by_ticker_div = fetch_all(
        conn,
        f"""
        WITH u AS (
            SELECT relationship_pattern, unnest([ticker_e1, ticker_e2]) AS t
            FROM read_parquet('{p2s}')
            WHERE ticker_e1 IS NOT NULL OR ticker_e2 IS NOT NULL
        )
        SELECT relationship_pattern, COUNT(DISTINCT t)::BIGINT AS distinct_tickers
        FROM u
        WHERE t IS NOT NULL
        GROUP BY 1
        ORDER BY distinct_tickers DESC, relationship_pattern ASC
        LIMIT 50
        """,
    )

    pattern_buckets: dict[str, Counter[str]] = {
        "likely_useful": Counter(),
        "maybe_useful": Counter(),
        "likely_noisy": Counter(),
    }
    for row in patterns_by_freq:
        pat = row.get("relationship_pattern")
        b = classify_pattern(str(pat) if pat is not None else "")
        pattern_buckets[b][str(pat)] += int(row.get("path_count") or 0)

    top_middle = fetch_all(
        conn,
        f"""
        SELECT node_b AS node, COUNT(*)::BIGINT AS n
        FROM read_parquet('{p2s}')
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 40
        """,
    )
    top_endpoints = fetch_all(
        conn,
        f"""
        SELECT node, SUM(n) AS n FROM (
            SELECT node_a AS node, COUNT(*)::BIGINT AS n FROM read_parquet('{p2s}') GROUP BY 1
            UNION ALL
            SELECT node_c AS node, COUNT(*)::BIGINT AS n FROM read_parquet('{p2s}') GROUP BY 1
        ) x
        GROUP BY node
        ORDER BY n DESC
        LIMIT 40
        """,
    )

    evidence_stats = fetch_all(
        conn,
        f"""
        WITH p AS (
            SELECT * FROM read_parquet('{p2s}')
        ),
        j AS (
            SELECT
                p.*,
                c1.chunk_text AS ct1,
                c2.chunk_text AS ct2
            FROM p
            LEFT JOIN read_parquet('{chs}') c1 ON p.chunk_key_1 = c1.chunk_key
            LEFT JOIN read_parquet('{chs}') c2 ON p.chunk_key_2 = c2.chunk_key
        )
        SELECT
            AVG(
                CASE
                    WHEN ct1 IS NOT NULL AND LENGTH(TRIM(CAST(ct1 AS VARCHAR))) > 0
                     AND ct2 IS NOT NULL AND LENGTH(TRIM(CAST(ct2 AS VARCHAR))) > 0
                    THEN 1.0 ELSE 0.0
                END
            ) AS frac_both_nonempty,
            AVG(
                CASE
                    WHEN ct1 IS NOT NULL AND LENGTH(TRIM(CAST(ct1 AS VARCHAR))) > 0 THEN 1.0 ELSE 0.0
                END
            ) AS frac_hop1_nonempty,
            AVG(
                CASE
                    WHEN ct2 IS NOT NULL AND LENGTH(TRIM(CAST(ct2 AS VARCHAR))) > 0 THEN 1.0 ELSE 0.0
                END
            ) AS frac_hop2_nonempty
        FROM j
        """,
    )[0]

    evidence_layout = fetch_all(
        conn,
        f"""
        SELECT
            SUM(CASE WHEN chunk_key_1 = chunk_key_2 THEN 1 ELSE 0 END)::BIGINT AS same_chunk,
            SUM(CASE WHEN chunk_key_1 <> chunk_key_2 AND source_file_e1 = source_file_e2 THEN 1 ELSE 0 END)::BIGINT AS same_file_diff_chunk,
            SUM(CASE WHEN source_file_e1 <> source_file_e2 THEN 1 ELSE 0 END)::BIGINT AS cross_source_file
        FROM read_parquet('{p2s}')
        """,
    )[0]

    generic_stop_candidates = [
        r["node"]
        for r in top_endpoints[:25]
        if r["node"] and len(str(r["node"])) < 40
    ]

    multihop_info = inspect_multihop(mh)

    # --- Review sample via DuckDB + pandas
    join_snip = f"""
    SELECT
        p.*,
        LEFT(CAST(c1.chunk_text AS VARCHAR), 220) AS evidence_snippet_1,
        LEFT(CAST(c2.chunk_text AS VARCHAR), 220) AS evidence_snippet_2,
        LEFT(CAST(c3.chunk_text AS VARCHAR), 220) AS evidence_snippet_3
    FROM sample_tbl p
    LEFT JOIN read_parquet('{chs}') c1 ON p.chunk_key_1 = c1.chunk_key
    LEFT JOIN read_parquet('{chs}') c2 ON p.chunk_key_2 = c2.chunk_key
    LEFT JOIN read_parquet('{chs}') c3 ON p.chunk_key_3 = c3.chunk_key
    """

    samples_2hop = fetch_all(
        conn,
        f"""
        WITH p AS (SELECT * FROM read_parquet('{p2s}'))
        SELECT * FROM (
            SELECT *, row_number() OVER (ORDER BY hash(path_id)) AS rn
            FROM p
        ) WHERE rn <= 600
        """,
    )
    # noisy
    samples_noisy = fetch_all(
        conn,
        f"""
        WITH p AS (
            SELECT * FROM read_parquet('{p2s}')
            WHERE has_discloses
               OR path_scope = 'cross_ticker'
               OR CAST(relationship_pattern AS VARCHAR) ILIKE '%discloses%'
               OR CAST(relationship_pattern AS VARCHAR) ILIKE '%face%'
        )
        SELECT * FROM (
            SELECT *, row_number() OVER (ORDER BY hash(path_id)) AS rn
            FROM p
        ) WHERE rn <= 40
        """,
    )
    samples_3hop: list[dict[str, Any]] = []
    if p3_exists and n_3 > 0:
        samples_3hop = fetch_all(
            conn,
            f"""
            WITH p AS (SELECT * FROM read_parquet('{p3s}'))
            SELECT * FROM (
                SELECT *, row_number() OVER (ORDER BY hash(path_id)) AS rn
                FROM p
            ) WHERE rn <= 40
            """,
        )

    def enrich_rows(rows: list[dict[str, Any]], cohort: str) -> list[dict[str, Any]]:
        if not rows:
            return []
        df = pandas.DataFrame(rows)
        conn.register("sample_tbl", df)
        enriched = fetch_all(conn, f"SELECT * FROM ({join_snip}) s")
        conn.unregister("sample_tbl")
        for r in enriched:
            r["sample_cohort"] = cohort
            r["pattern_quality_bucket"] = classify_pattern(
                str(r.get("relationship_pattern") or "")
            )
            r["manual_notes"] = ""
            r["manual_ok_for_qa"] = ""
            r["manual_reviewer"] = ""
        return enriched

    def take_unique_raw(
        rows: list[dict[str, Any]], cap: int, seen: set[str]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            if len(out) >= cap:
                break
            pid = str(r.get("path_id") or "")
            if pid in seen:
                continue
            seen.add(pid)
            out.append(r)
        return out

    seen_ids: set[str] = set()
    # Reserve disjoint slots: noisy and 3-hop first so they are not displaced by the broad 2-hop slice.
    noisy_raw = take_unique_raw(samples_noisy, 40, seen_ids)
    three_raw = take_unique_raw(samples_3hop or [], 40, seen_ids)
    two_raw = take_unique_raw(samples_2hop, 120, seen_ids)

    merged: list[dict[str, Any]] = []
    merged.extend(enrich_rows(two_raw, "2hop_general"))
    merged.extend(enrich_rows(three_raw, "3hop_sample"))
    merged.extend(enrich_rows(noisy_raw, "noisy_edge_case"))

    if len(merged) < 200:
        need = 200 - len(merged)
        existing_sql = ",".join(
            "'" + str(pid).replace("'", "''") + "'" for pid in seen_ids
        )
        more = fetch_all(
            conn,
            f"""
            SELECT * FROM read_parquet('{p2s}')
            WHERE path_id NOT IN ({existing_sql})
            ORDER BY hash(path_id)
            LIMIT {need}
            """,
        )
        merged.extend(enrich_rows(more, "2hop_backfill"))
        for r in more:
            seen_ids.add(str(r.get("path_id") or ""))

    merged = merged[:200]

    preferred_cols = [
        "sample_cohort",
        "pattern_quality_bucket",
        "path_id",
        "hop_count",
        "relationship_pattern",
        "path_scope",
        "has_discloses",
        "disclose_bucket",
        "tickers",
        "source_files",
        "ticker_e1",
        "ticker_e2",
        "ticker_e3",
        "node_a",
        "rel_1",
        "node_b",
        "rel_2",
        "node_c",
        "rel_3",
        "node_d",
        "triplet_id_1",
        "triplet_id_2",
        "triplet_id_3",
        "edge_id_1",
        "edge_id_2",
        "edge_id_3",
        "chunk_key_1",
        "chunk_key_2",
        "chunk_key_3",
        "source_file_e1",
        "source_file_e2",
        "source_file_e3",
        "page_id_e1",
        "chunk_id_e1",
        "page_id_e2",
        "chunk_id_e2",
        "page_id_e3",
        "chunk_id_e3",
        "year_e1",
        "year_e2",
        "year_e3",
        "endpoint_a_degree",
        "middle_b_degree",
        "endpoint_c_degree",
        "quality_flags_json",
        "evidence_snippet_1",
        "evidence_snippet_2",
        "evidence_snippet_3",
        "manual_ok_for_qa",
        "manual_notes",
        "manual_reviewer",
    ]
    for r in merged:
        for c in preferred_cols:
            if c not in r:
                r[c] = ""
    df_out = pandas.DataFrame(merged)
    cols = [c for c in preferred_cols if c in df_out.columns] + [
        c for c in df_out.columns if c not in preferred_cols
    ]
    df_out = df_out.loc[:, cols]
    df_out.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)

    broad_rel_flags = fetch_all(
        conn,
        f"""
        SELECT
            SUM(CASE WHEN CAST(relationship_pattern AS VARCHAR) ILIKE '%discloses%' THEN 1 ELSE 0 END)::BIGINT AS with_discloses,
            SUM(CASE WHEN CAST(relationship_pattern AS VARCHAR) ILIKE '%face%' THEN 1 ELSE 0 END)::BIGINT AS with_face,
            SUM(CASE WHEN CAST(relationship_pattern AS VARCHAR) ILIKE '%increase%' THEN 1 ELSE 0 END)::BIGINT AS with_increase,
            SUM(CASE WHEN CAST(relationship_pattern AS VARCHAR) ILIKE '%introduces%' THEN 1 ELSE 0 END)::BIGINT AS with_introduces
        FROM read_parquet('{p2s}')
        """,
    )[0]

    scope_3: list[dict[str, Any]] = []
    if p3_exists and n_3 > 0:
        scope_3 = fetch_all(
            conn,
            f"""
            SELECT path_scope, COUNT(*)::BIGINT AS n
            FROM read_parquet('{p3s}')
            GROUP BY 1
            ORDER BY n DESC
            """,
        )

    def bucket_top_pairs(c: Counter[str], k: int = 15) -> list[dict[str, Any]]:
        return [{"pattern": p, "paths": n} for p, n in c.most_common(k)]

    generated = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "generated_at_utc": generated,
        "scope_note": "Audit of composed paths for QA suitability; individual FinReflectKG triplets retain KG provenance.",
        "inputs": {
            "candidate_paths_2hop": str(p2),
            "candidate_paths_3hop": str(p3) if p3_exists else None,
            "chunks": str(ch),
            "multihop_json": multihop_info["path"] if multihop_info else None,
        },
        "pool_summary": {
            "total_2hop_paths": n_2,
            "total_3hop_paths": n_3 if p3_exists else 0,
            "unique_tickers_union_e1_e2_2hop": utickers,
            "unique_source_files_union_2hop": ufiles,
            "unique_chunk_keys_union_k1_k2_2hop": uchunks,
            "unique_relationship_patterns_2hop": upatterns,
            "distribution_hop_count": hop_dist,
            "distribution_path_scope_2hop": scope_dist,
            "distribution_path_scope_3hop_sample": scope_3,
        },
        "multihop_schema_comparison": multihop_info,
        "pattern_diagnostics_2hop": {
            "top_50_by_frequency": patterns_by_freq,
            "top_50_by_distinct_tickers": patterns_by_ticker_div,
            "bucket_counts_weighted_by_paths": {
                k: sum(pattern_buckets[k].values()) for k in pattern_buckets
            },
            "bucket_top_patterns": {k: bucket_top_pairs(pattern_buckets[k]) for k in pattern_buckets},
            "broad_relation_flags_path_counts_2hop": broad_rel_flags,
        },
        "node_evidence_diagnostics_2hop": {
            "top_middle_nodes_node_b": top_middle,
            "top_endpoint_nodes_node_a_union_c": top_endpoints,
            "candidate_stop_nodes_heuristic": generic_stop_candidates,
            "chunk_text_nonempty_rates": evidence_stats,
            "evidence_layout_counts": evidence_layout,
        },
        "review_csv": {"path": str(out_csv), "row_target": 200, "rows_written": len(merged)},
        "cohort_counts_in_csv": dict(Counter(r.get("sample_cohort") for r in merged)),
        "recommendations": {
            "multihop_reuse_stance": "schema_inspiration_partial_adaptation",
            "recommended_final_question_count_range": "40-60 per project charter",
            "three_hop_sample_usable_for_pilot": bool(p3_exists and n_3 > 0),
            "three_hop_caveat": "3-hop file is a bounded sample from mining script, not exhaustive; use for pilot review before scaling.",
        },
    }

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    schema_doc = proposed_eval_schema()
    schema_doc["generated_at_utc"] = generated
    out_schema.write_text(json.dumps(schema_doc, indent=2), encoding="utf-8")

    # --- Markdown
    def pct(x: Any) -> str:
        if x is None:
            return "N/A"
        try:
            return f"{float(x) * 100:.2f}%"
        except (TypeError, ValueError):
            return str(x)

    likely_top = bucket_top_pairs(pattern_buckets["likely_useful"], 12)
    noisy_top = bucket_top_pairs(pattern_buckets["likely_noisy"], 12)
    md_lines = [
        "# Candidate path quality audit (2024 slice)",
        "",
        f"- Generated (UTC): `{generated}`",
        "- **Interpretation:** Triplets in FinReflectKG carry provenance; this audit judges whether **composed** multi-hop paths are suitable as scaffolding for NL QA.",
        "",
        "## Pool summary",
        "",
        f"- **2-hop paths:** {n_2:,}",
        f"- **3-hop paths (file):** {n_3:,}" + ("" if p3_exists else " *(parquet not present)*"),
        f"- **Unique tickers (e1∪e2, 2-hop):** {utickers:,}",
        f"- **Unique source files (2-hop):** {ufiles:,}",
        f"- **Unique chunk keys (k1∪k2, 2-hop):** {uchunks:,}",
        f"- **Unique relationship patterns (2-hop):** {upatterns:,}",
        "",
        "### Hop count distribution (2-hop file + 3-hop file if present)",
        "",
    ]
    for row in hop_dist:
        md_lines.append(f"- `hop_count={row.get('hop_count')}`: **{int(row.get('n') or 0):,}**")
    md_lines.extend(["", "### path_scope (2-hop)", ""])
    for row in scope_dist:
        md_lines.append(f"- `{row.get('path_scope')}`: **{int(row.get('n') or 0):,}**")
    if scope_3:
        md_lines.extend(["", "### path_scope (3-hop sample)", ""])
        for row in scope_3:
            md_lines.append(f"- `{row.get('path_scope')}`: **{int(row.get('n') or 0):,}**")

    md_lines.extend(
        [
            "",
            "## MultiHop JSON comparison",
            "",
        ]
    )
    if multihop_info:
        md_lines.append(f"- Loaded: `{multihop_info['path']}` ({multihop_info['num_questions']} questions).")
        md_lines.append(
            "- MultiHop provides NL `question` / `answer`, `pattern`, `entities`, `entity_types`, "
            "`hop_count`, `document_relationship`, and `path_data` hop chunks "
            "(`chunk_text`, `source_file`, `page_id`, `chunk_id`)."
        )
        md_lines.append(
            "- **Missing vs our needs:** `triplet_id`, `edge_id`, `chunk_key`, explicit per-hop `ticker`/`year` "
            "(derivable from filenames); our parquet paths add these for FinReflectKG joins."
        )
    else:
        md_lines.append(
            f"- `final_master_dataset.json` not found at `{mh}` — skipped schema comparison."
        )

    md_lines.extend(
        [
            "",
            "## Proposed local eval schema",
            "",
            f"See `{out_schema.name}` for field-level stub (MultiHop-inspired + provenance IDs).",
            "",
            "## Relationship patterns (2-hop)",
            "",
            "### Top frequencies (first 15 of 50)",
            "",
        ]
    )
    for row in patterns_by_freq[:15]:
        md_lines.append(
            f"- `{row.get('relationship_pattern')}`: **{int(row.get('path_count') or 0):,}**"
        )
    md_lines.extend(["", "### Broad relation path counts", ""])
    for k, v in broad_rel_flags.items():
        md_lines.append(f"- `{k}`: **{int(v or 0):,}** paths")

    md_lines.extend(["", "### Bucket summaries (heuristic)", ""])
    for name, c in pattern_buckets.items():
        md_lines.append(f"- **{name}** (paths): **{sum(c.values()):,}**")

    md_lines.extend(["", "## Nodes & evidence (2-hop)", ""])
    md_lines.append(
        f"- **Both hop chunk texts non-empty (joined to chunks):** {pct(evidence_stats.get('frac_both_nonempty'))}"
    )
    md_lines.append(
        f"- **Hop1 non-empty:** {pct(evidence_stats.get('frac_hop1_nonempty'))}; "
        f"**Hop2 non-empty:** {pct(evidence_stats.get('frac_hop2_nonempty'))}"
    )
    md_lines.extend(
        [
            "",
            "### Same-chunk / same-file / cross-file",
            "",
            f"- **Same chunk key (k1=k2):** {int(evidence_layout.get('same_chunk') or 0):,}",
            f"- **Same source file, different chunk:** {int(evidence_layout.get('same_file_diff_chunk') or 0):,}",
            f"- **Cross source file:** {int(evidence_layout.get('cross_source_file') or 0):,}",
            "",
            "### Candidate stop-nodes (frequent endpoints, heuristic list)",
            "",
        ]
    )
    for n in generic_stop_candidates[:20]:
        md_lines.append(f"- `{n}`")

    md_lines.extend(
        [
            "",
            "## Review sample CSV",
            "",
            f"- `{out_csv}` — **{len(merged)}** rows",
            f"- Cohort counts: `{report['cohort_counts_in_csv']}`",
            "",
            "---",
            "",
            "## Recommendations (manual review)",
            "",
            "### Relationship patterns to prioritize",
            "",
        ]
    )
    for item in likely_top:
        md_lines.append(f"- `{item['pattern']}` (~{item['paths']} paths in top-frequency slice)")
    md_lines.extend(
        [
            "",
            "### Patterns to be cautious with",
            "",
        ]
    )
    for item in noisy_top:
        md_lines.append(f"- `{item['pattern']}` (~{item['paths']} paths)")
    md_lines.append(
        "- Any pattern dominated by **`discloses`**, **`face`**, **`increase`**, **`introduces`**, or token **`us`** as a relation — "
        "often generic or stylistically noisy for precise QA unless paired with specific object entities."
    )
    md_lines.extend(
        [
            "",
            "### Candidate stop-nodes",
            "",
            "High-frequency endpoints (see table in JSON) often behave like **generic financial concepts** "
            "(e.g. common metrics). Prefer questions that disambiguate company, time, or filing segment.",
            "",
            "### 3-hop paths",
            "",
        ]
    )
    if p3_exists and n_3 > 0:
        md_lines.append(
            f"- **Usable for pilot review:** yes — **{n_3:,}** bounded-sample rows exist; validate chain coherence "
            "and chunk alignment before expanding."
        )
    else:
        md_lines.append("- **3-hop sample parquet not found** — run mining with `--enable-3hop-sample` if 3-hop review is needed.")

    md_lines.extend(
        [
            "",
            "### Recommended final question count",
            "",
            "- **40–60** curated items (per charter): enough for manual QA/evidence control; "
            "draw from diversified `relationship_pattern` × `path_scope` cells after this audit.",
            "",
            "### FinReflectKG-MultiHop stance",
            "",
            "- **Do not use as drop-in eval** (license, year/ticker universe, missing triplet IDs).",
            "- **Use as schema/design inspiration** and optional rubric reference; **continue custom** curation on the 2024 slice with full provenance.",
            "",
        ]
    )

    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"Wrote {out_csv} ({len(merged)} rows)")
    print(f"Wrote {out_schema}")


if __name__ == "__main__":
    main()
