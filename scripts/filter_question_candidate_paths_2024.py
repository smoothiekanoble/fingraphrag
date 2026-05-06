#!/usr/bin/env python3
"""
Stricter QA-oriented filter on mined candidate paths (pilot pool only).

Does not modify raw candidate_paths_*.parquet. Does not generate NL questions.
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


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def fetch_all(conn: Any, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [{cols[i]: row[i] for i in range(len(cols))} for row in cur.fetchall()]


def fetch_one(conn: Any, sql: str, params: list[Any] | None = None) -> Any:
    rows = conn.execute(sql, params or []).fetchall()
    return rows[0][0] if rows else None


# First-pass QA filter — not a universal KG blacklist (documented in reports).
GENERIC_MIDDLE_SUBSTRINGS = [
    "corporate",
    "operating revenue",
    "operating revenues",
    "aoci",
    "accumulated other comprehensive",
    "level 2 input",
    "level 3 input",
    "cybersecurity team",
    "kpmg",
    "deloitte",
    "ey ",
    "ernst",
    "pwc",
    "registrant",
    "utility registrant",
    "our customers",
    "customers ",
    "supplier",
    "suppliers",
    "distributor",
    "distributors",
    "the company",
    "management",
    "table of contents",
]

NOISY_RELATIONS_EXACT = {
    "us",
    "face",
    "include",
    "record",
    "served_at",
    "regulates",
    "introduces",
    "increase",
}

PREFERRED_PATTERNS = [
    "depends_on|impacted_by",
    "depends_on|subject_to",
    "operates_in|subject_to",
    "has_stake_in|acquires",
    "has_stake_in|issues",
    "has_stake_in|issue",
    "impacted_by|negatively_impacts",
]

MIN_CHUNK_CHARS = 80
DEFAULT_OUTPUT_CAP = 3500
MAX_OUTPUT_CAP = 5000
MIN_OUTPUT_CAP = 2000
MAX_CROSS_FRAC = 0.18


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--paths-2hop",
        default="data/processed/finreflectkg_2024/candidate_paths_2hop.parquet",
    )
    ap.add_argument(
        "--paths-3hop",
        default="data/processed/finreflectkg_2024/candidate_paths_3hop_sample.parquet",
    )
    ap.add_argument("--nodes", default="data/processed/finreflectkg_2024/nodes_2024.parquet")
    ap.add_argument("--chunks", default="data/processed/finreflectkg_2024/chunks_2024.parquet")
    ap.add_argument(
        "--manual-csv",
        default="artifacts/reports/candidate_path_review_sample.csv",
    )
    ap.add_argument(
        "--out-parquet",
        default="data/processed/finreflectkg_2024/question_candidate_paths_2024.parquet",
    )
    ap.add_argument(
        "--out-report-json",
        default="artifacts/reports/question_candidate_filter_report.json",
    )
    ap.add_argument(
        "--out-report-md",
        default="artifacts/reports/question_candidate_filter_report.md",
    )
    ap.add_argument(
        "--out-review-csv",
        default="artifacts/reports/question_candidate_review_sample.csv",
    )
    ap.add_argument("--output-cap", type=int, default=DEFAULT_OUTPUT_CAP)
    ap.add_argument("--min-chunk-chars", type=int, default=MIN_CHUNK_CHARS)
    return ap.parse_args()


def load_manual_review(
    path: Path,
) -> tuple[dict[str, float], Counter[str], Counter[str], Counter[str], Counter[str], int]:
    """path_id -> score delta; pattern/node tallies from 'no' rows; label counts."""
    if not path.is_file():
        return {}, Counter(), Counter(), Counter(), Counter(), 0
    df = pandas.read_csv(path)
    if df.empty:
        return {}, Counter(), Counter(), Counter(), Counter(), 0
    col = None
    for c in df.columns:
        if str(c).strip().lower() == "manual_ok_for_qa":
            col = c
            break
    if col is None:
        return {}, Counter(), Counter(), Counter(), Counter(), 0

    deltas: dict[str, float] = {}
    pat_no: Counter[str] = Counter()
    mid_no: Counter[str] = Counter()
    pat_yes: Counter[str] = Counter()
    mid_yes: Counter[str] = Counter()
    labeled = 0

    for _, row in df.iterrows():
        pid = str(row.get("path_id") or "").strip()
        if not pid:
            continue
        raw = row.get(col)
        if pandas.isna(raw) or str(raw).strip() == "":
            continue
        labeled += 1
        v = str(raw).strip().lower()
        if v in ("y", "yes", "true", "1"):
            deltas[pid] = deltas.get(pid, 0) + 5.0
            rp = row.get("relationship_pattern")
            nb = row.get("node_b")
            if pandas.notna(rp):
                pat_yes[str(rp)] += 1
            if pandas.notna(nb):
                mid_yes[str(nb).lower()[:120]] += 1
        elif v in ("m", "maybe", "partial"):
            deltas[pid] = deltas.get(pid, 0) + 2.0
            rp = row.get("relationship_pattern")
            nb = row.get("node_b")
            if pandas.notna(rp):
                pat_yes[str(rp)] += 1
            if pandas.notna(nb):
                mid_yes[str(nb).lower()[:120]] += 1
        elif v in ("n", "no", "false", "0", "bad"):
            deltas[pid] = deltas.get(pid, 0) - 25.0
            rp = row.get("relationship_pattern")
            nb = row.get("node_b")
            if pandas.notna(rp):
                pat_no[str(rp)] += 1
            if pandas.notna(nb):
                mid_no[str(nb).lower()[:120]] += 1

    return deltas, pat_no, mid_no, pat_yes, mid_yes, labeled


def generic_middle_sql_case() -> str:
    """DuckDB CASE: 1 if hits generic substring blacklist (first-pass filter)."""
    conds = []
    for g in GENERIC_MIDDLE_SUBSTRINGS:
        esc = g.replace("'", "''")
        conds.append(f"LOWER(CAST(node_b AS VARCHAR)) LIKE '%{esc}%'")
    audit_ok = (
        "(LOWER(CAST(relationship_pattern AS VARCHAR)) LIKE '%audit%' "
        "OR LOWER(CAST(relationship_pattern AS VARCHAR)) LIKE '%auditor%')"
    )
    return f"""
        CASE
            WHEN {audit_ok} AND (
                LOWER(CAST(node_b AS VARCHAR)) LIKE '%kpmg%'
                OR LOWER(CAST(node_b AS VARCHAR)) LIKE '%deloitte%'
            ) THEN 0
            WHEN {' OR '.join(conds)} THEN 1
            ELSE 0
        END
    """


def build_scored_sql(
    p2: str,
    p3: str | None,
    nodes: str,
    chunks: str,
    min_chunk: int,
    manual_pattern_penalty: dict[str, float],
) -> str:
    """Single DuckDB query: union paths, join evidence + nodes, score."""
    union_parts = [f"SELECT * FROM read_parquet('{p2}')"]
    if p3:
        union_parts.append(f"SELECT * FROM read_parquet('{p3}')")
    union_sql = " UNION ALL BY NAME ".join(union_parts)

    # Manual pattern penalties as VALUES — small dict
    if manual_pattern_penalty:
        vals = ", ".join(
            f"('{k.replace(chr(39), chr(39)+chr(39))}', {v})"
            for k, v in manual_pattern_penalty.items()
        )
        manual_pat_cte = f"manual_pattern_penalty(pattern, penalty) AS (VALUES {vals})"
    else:
        manual_pat_cte = (
            "manual_pattern_penalty(pattern, penalty) AS "
            "(SELECT CAST(NULL AS VARCHAR) AS pattern, CAST(NULL AS DOUBLE) AS penalty WHERE FALSE)"
        )

    preferred_cases = " OR ".join(
        f"LOWER(CAST(relationship_pattern AS VARCHAR)) = '{p}'" for p in PREFERRED_PATTERNS
    )

    noisy_rel_check = (
        f"LOWER(CAST(rel_1 AS VARCHAR)) IN ({','.join(repr(x) for x in sorted(NOISY_RELATIONS_EXACT))}) "
        f"OR LOWER(CAST(rel_2 AS VARCHAR)) IN ({','.join(repr(x) for x in sorted(NOISY_RELATIONS_EXACT))}) "
        f"OR (rel_3 IS NOT NULL AND LOWER(CAST(rel_3 AS VARCHAR)) IN ({','.join(repr(x) for x in sorted(NOISY_RELATIONS_EXACT))}))"
    )

    disclose_heavy = (
        "(LOWER(CAST(rel_1 AS VARCHAR)) = 'discloses' AND LOWER(CAST(rel_2 AS VARCHAR)) = 'discloses') "
        "OR LOWER(CAST(relationship_pattern AS VARCHAR)) = 'discloses|discloses' "
        "OR LOWER(CAST(relationship_pattern AS VARCHAR)) LIKE 'discloses|discloses|%' "
        "OR LOWER(CAST(relationship_pattern AS VARCHAR)) LIKE '%|discloses|discloses'"
    )

    return f"""
    WITH
    {manual_pat_cte},
    raw AS (
        {union_sql}
    ),
    ch AS (SELECT chunk_key, chunk_text FROM read_parquet('{chunks}')),
    n AS (SELECT node_name, total_degree, observed_types FROM read_parquet('{nodes}')),
    base AS (
        SELECT
            r.*,
            c1.chunk_text AS ct1,
            c2.chunk_text AS ct2,
            c3.chunk_text AS ct3,
            nm.total_degree AS middle_node_degree_joined,
            nm.observed_types AS middle_observed_types,
            (c1.chunk_key IS NOT NULL) AS ck1_ok,
            (c2.chunk_key IS NOT NULL) AS ck2_ok,
            (r.hop_count < 3 OR c3.chunk_key IS NOT NULL) AS ck3_ok,
            LENGTH(TRIM(CAST(c1.chunk_text AS VARCHAR))) AS len1,
            LENGTH(TRIM(CAST(c2.chunk_text AS VARCHAR))) AS len2,
            LENGTH(TRIM(CAST(c3.chunk_text AS VARCHAR))) AS len3,
            {generic_middle_sql_case()}::INTEGER AS generic_middle_hit
        FROM raw r
        LEFT JOIN ch c1 ON r.chunk_key_1 = c1.chunk_key
        LEFT JOIN ch c2 ON r.chunk_key_2 = c2.chunk_key
        LEFT JOIN ch c3 ON r.chunk_key_3 = c3.chunk_key
        LEFT JOIN n nm ON LOWER(TRIM(CAST(r.node_b AS VARCHAR))) = LOWER(TRIM(CAST(nm.node_name AS VARCHAR)))
    ),
    gated AS (
        SELECT
            b.*,
            (
                b.source_file_e1 IS NOT NULL AND CAST(b.source_file_e1 AS VARCHAR) <> ''
                AND b.source_file_e2 IS NOT NULL AND CAST(b.source_file_e2 AS VARCHAR) <> ''
                AND b.page_id_e1 IS NOT NULL AND CAST(b.page_id_e1 AS VARCHAR) <> ''
                AND b.chunk_id_e1 IS NOT NULL AND CAST(b.chunk_id_e1 AS VARCHAR) <> ''
                AND b.page_id_e2 IS NOT NULL AND CAST(b.page_id_e2 AS VARCHAR) <> ''
                AND b.chunk_id_e2 IS NOT NULL AND CAST(b.chunk_id_e2 AS VARCHAR) <> ''
                AND (b.hop_count < 3 OR (
                    b.source_file_e3 IS NOT NULL AND CAST(b.source_file_e3 AS VARCHAR) <> ''
                    AND b.page_id_e3 IS NOT NULL AND CAST(b.page_id_e3 AS VARCHAR) <> ''
                    AND b.chunk_id_e3 IS NOT NULL AND CAST(b.chunk_id_e3 AS VARCHAR) <> ''
                ))
            ) AS meta_ok,
            (
                b.ck1_ok AND b.ck2_ok AND b.ck3_ok
                AND b.len1 >= {min_chunk}
                AND b.len2 >= {min_chunk}
                AND (b.hop_count < 3 OR b.len3 >= {min_chunk})
            ) AS evidence_ok,
            ({noisy_rel_check}) AS has_noisy_relation,
            ({disclose_heavy}) AS disclose_heavy_pattern,
            ({preferred_cases}) AS preferred_pattern
        FROM base b
    ),
    scored AS (
        SELECT
            g.*,
            CASE
                WHEN g.path_scope = 'intra_source_file' THEN 28.0
                WHEN g.path_scope = 'intra_ticker' THEN 18.0
                ELSE 4.0
            END AS score_scope,
            CASE WHEN g.preferred_pattern THEN 22.0 ELSE 0.0 END AS score_pattern_bonus,
            CASE
                WHEN g.generic_middle_hit = 1 THEN -45.0
                WHEN COALESCE(g.middle_node_degree_joined, g.middle_b_degree, 0) > 350 THEN -25.0
                WHEN COALESCE(g.middle_node_degree_joined, g.middle_b_degree, 0) > 220 THEN -12.0
                ELSE 8.0
            END AS score_middle,
            CASE
                WHEN g.evidence_ok AND g.meta_ok THEN 18.0
                WHEN g.evidence_ok THEN 10.0
                ELSE -80.0
            END AS score_evidence,
            CASE
                WHEN g.path_scope = 'cross_ticker' AND NOT g.preferred_pattern AND g.generic_middle_hit = 0 THEN -18.0
                WHEN g.path_scope = 'cross_ticker' AND g.generic_middle_hit = 1 THEN -35.0
                ELSE 0.0
            END AS score_cross_penalty,
            CASE WHEN g.has_noisy_relation OR g.disclose_heavy_pattern THEN -100.0 ELSE 0.0 END AS score_noisy_rel_penalty,
            COALESCE(mpp.penalty, 0.0) AS score_manual_pattern_penalty
        FROM gated g
        LEFT JOIN manual_pattern_penalty mpp
            ON LOWER(CAST(g.relationship_pattern AS VARCHAR)) = LOWER(mpp.pattern)
    ),
    final AS (
        SELECT
            s.*,
            LEAST(100.0, GREATEST(0.0,
                48.0
                + s.score_scope
                + s.score_pattern_bonus
                + s.score_middle
                + s.score_evidence
                + s.score_cross_penalty
                + s.score_noisy_rel_penalty
                + s.score_manual_pattern_penalty
            )) AS qa_candidate_score_base,
            CASE
                WHEN s.has_noisy_relation OR s.disclose_heavy_pattern THEN 1
                WHEN NOT s.evidence_ok OR NOT s.meta_ok THEN 1
                ELSE 0
            END AS hard_exclude_noisy_rel_or_evidence
        FROM scored s
    )
    SELECT
        f.*,
        CASE
            WHEN f.hard_exclude_noisy_rel_or_evidence = 1 THEN 'weak_or_noisy'
            WHEN f.generic_middle_hit = 1 THEN 'weak_or_noisy'
            WHEN f.qa_candidate_score_base >= 74 THEN 'strong_candidate'
            WHEN f.qa_candidate_score_base >= 58 THEN 'maybe_candidate'
            ELSE 'weak_or_noisy'
        END AS qa_filter_bucket,
        json_object(
            'scope_pts', f.score_scope,
            'pattern_bonus', f.score_pattern_bonus,
            'middle_pts', f.score_middle,
            'evidence_pts', f.score_evidence,
            'cross_penalty', f.score_cross_penalty,
            'noisy_rel_penalty', f.score_noisy_rel_penalty,
            'manual_pattern_penalty', f.score_manual_pattern_penalty,
            'generic_middle_hit', f.generic_middle_hit,
            'preferred_pattern', f.preferred_pattern,
            'evidence_ok', f.evidence_ok,
            'meta_ok', f.meta_ok
        ) AS qa_score_breakdown
    FROM final f
    """


def apply_path_manual_deltas(
    conn: Any, table_name: str, deltas: dict[str, float]
) -> None:
    if not deltas:
        return
    conn.execute(
        f"ALTER TABLE {table_name} ADD COLUMN manual_review_delta DOUBLE DEFAULT 0"
    )
    # DuckDB update from list - use CASE
    # Simpler: re-read - register pandas and UPDATE via join
    ids = list(deltas.keys())
    df = pandas.DataFrame({"path_id": ids, "manual_delta": [deltas[i] for i in ids]})
    conn.register("manual_d", df)
    conn.execute(
        f"""
        UPDATE {table_name} t
        SET manual_review_delta = m.manual_delta,
            qa_candidate_score = LEAST(100.0, GREATEST(0.0, t.qa_candidate_score + m.manual_delta))
        FROM manual_d m
        WHERE t.path_id = m.path_id
        """
    )
    # Recompute bucket after manual delta (only if not hard excluded)
    conn.execute(
        f"""
        UPDATE {table_name}
        SET qa_filter_bucket = CASE
            WHEN hard_exclude_noisy_rel_or_evidence = 1 OR generic_middle_hit = 1 THEN 'weak_or_noisy'
            WHEN qa_candidate_score >= 74 THEN 'strong_candidate'
            WHEN qa_candidate_score >= 58 THEN 'maybe_candidate'
            ELSE 'weak_or_noisy'
        END
        """
    )
    conn.unregister("manual_d")


def cross_ticker_cap_selection(
    conn: Any, source_table: str, cap: int, max_cross_frac: float
) -> None:
    """Create table selected_out with row order respecting cross_ticker cap."""
    max_cross = int(cap * max_cross_frac)
    conn.execute("DROP TABLE IF EXISTS selected_out")
    conn.execute(
        f"""
        CREATE TABLE selected_order AS
        SELECT *,
            ROW_NUMBER() OVER (
                ORDER BY
                    CASE qa_filter_bucket WHEN 'strong_candidate' THEN 1 ELSE 2 END,
                    CASE path_scope
                        WHEN 'intra_source_file' THEN 1
                        WHEN 'intra_ticker' THEN 2
                        ELSE 3
                    END,
                    qa_candidate_score DESC,
                    hash(path_id)
            ) AS ord
        FROM {source_table}
        WHERE qa_filter_bucket IN ('strong_candidate', 'maybe_candidate')
        """
    )
    rows = fetch_all(conn, "SELECT * FROM selected_order ORDER BY ord")
    out: list[dict[str, Any]] = []
    cross = 0
    for r in rows:
        if len(out) >= cap:
            break
        is_cross = r.get("path_scope") == "cross_ticker"
        if is_cross and cross >= max_cross and len(out) > 200:
            continue
        out.append(r)
        if is_cross:
            cross += 1
    if not out:
        conn.execute(
            f"""
            CREATE TABLE selected_out AS
            SELECT * FROM {source_table} WHERE FALSE
            """
        )
        conn.execute("DROP TABLE IF EXISTS selected_order")
        return
    df = pandas.DataFrame(out)
    # drop helper columns
    drop_cols = [c for c in ("ord",) if c in df.columns]
    for c in drop_cols:
        del df[c]
    conn.register("sel_df", df)
    conn.execute("CREATE TABLE selected_out AS SELECT * FROM sel_df")
    conn.unregister("sel_df")
    conn.execute("DROP TABLE IF EXISTS selected_order")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    p2 = (root / args.paths_2hop).resolve()
    p3 = (root / args.paths_3hop).resolve()
    nodes_p = (root / args.nodes).resolve()
    chunks_p = (root / args.chunks).resolve()
    manual_p = (root / args.manual_csv).resolve()
    out_pq = (root / args.out_parquet).resolve()
    out_json = (root / args.out_report_json).resolve()
    out_md = (root / args.out_report_md).resolve()
    out_csv = (root / args.out_review_csv).resolve()
    for d in (out_pq.parent, out_json.parent, out_md.parent, out_csv.parent):
        d.mkdir(parents=True, exist_ok=True)

    if not p2.is_file():
        raise SystemExit(f"Missing {p2}")
    if not nodes_p.is_file() or not chunks_p.is_file():
        raise SystemExit("Missing nodes or chunks parquet")

    cap = max(MIN_OUTPUT_CAP, min(MAX_OUTPUT_CAP, int(args.output_cap)))

    manual_deltas, pat_no, mid_no, pat_yes, mid_yes, n_labeled = load_manual_review(manual_p)
    manual_pattern_penalty: dict[str, float] = {}
    for pat, cnt in pat_no.items():
        if cnt >= 2 and pat:
            manual_pattern_penalty[pat.lower()] = -10.0
    if len(manual_pattern_penalty) > 8:
        manual_pattern_penalty = dict(list(manual_pattern_penalty.items())[:8])

    p2s = sql_path(p2)
    p3s = sql_path(p3) if p3.is_file() else None
    nodes_s = sql_path(nodes_p)
    chunks_s = sql_path(chunks_p)

    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA enable_progress_bar=false")

    n_input_2 = int(fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(p2)]))
    n_input_3 = (
        int(fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(p3)]))
        if p3s
        else 0
    )

    scored_sql = build_scored_sql(p2s, p3s, nodes_s, chunks_s, int(args.min_chunk_chars), manual_pattern_penalty)
    conn.execute(f"CREATE TABLE all_scored AS {scored_sql}")

    # Base score column name fix: we computed qa_candidate_score_base; expose as qa_candidate_score
    conn.execute(
        """
        ALTER TABLE all_scored RENAME COLUMN qa_candidate_score_base TO qa_candidate_score
        """
    )

    apply_path_manual_deltas(conn, "all_scored", manual_deltas)

    # Cross-ticker stricter gate: downgrade cross_ticker to weak unless preferred or high score
    conn.execute(
        """
        UPDATE all_scored
        SET qa_filter_bucket = 'weak_or_noisy'
        WHERE path_scope = 'cross_ticker'
          AND preferred_pattern = FALSE
          AND qa_candidate_score < 70
          AND qa_filter_bucket != 'weak_or_noisy'
        """
    )

    cross_ticker_cap_selection(conn, "all_scored", cap, MAX_CROSS_FRAC)

    # Drop wide internal columns (chunk bodies) from shipped pilot pool; keep metadata + scores.
    conn.execute(
        """
        CREATE OR REPLACE VIEW selected_out_ship AS
        SELECT * EXCLUDE (
            ct1, ct2, ct3,
            len1, len2, len3,
            ck1_ok, ck2_ok, ck3_ok,
            score_scope, score_pattern_bonus, score_middle, score_evidence,
            score_cross_penalty, score_noisy_rel_penalty, score_manual_pattern_penalty
        )
        FROM selected_out
        """
    )
    conn.execute(
        f"COPY selected_out_ship TO '{sql_path(out_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    n_out = int(fetch_one(conn, "SELECT COUNT(*) FROM selected_out"))
    scope_out = fetch_all(
        conn,
        "SELECT path_scope, COUNT(*)::BIGINT AS n FROM selected_out GROUP BY 1 ORDER BY n DESC",
    )
    hop_out = fetch_all(
        conn,
        "SELECT hop_count, COUNT(*)::BIGINT AS n FROM selected_out GROUP BY 1 ORDER BY 1",
    )
    bucket_out = fetch_all(
        conn,
        "SELECT qa_filter_bucket, COUNT(*)::BIGINT AS n FROM selected_out GROUP BY 1",
    )

    # Exclusion / retention stats from all_scored
    def scope_counts(tbl: str) -> list[dict[str, Any]]:
        return fetch_all(
            conn,
            f"SELECT path_scope, qa_filter_bucket, COUNT(*)::BIGINT AS n FROM {tbl} GROUP BY 1, 2 ORDER BY 1, 2",
        )

    retained_scope = fetch_all(
        conn,
        """
        SELECT path_scope, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket IN ('strong_candidate', 'maybe_candidate')
        GROUP BY 1
        """,
    )
    weak_scope = fetch_all(
        conn,
        """
        SELECT path_scope, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy'
        GROUP BY 1
        """,
    )

    n_strong_maybe = int(
        fetch_one(
            conn,
            """
            SELECT COUNT(*) FROM all_scored
            WHERE qa_filter_bucket IN ('strong_candidate', 'maybe_candidate')
            """,
        )
    )

    n_3hop_retained = int(
        fetch_one(conn, "SELECT COUNT(*) FROM selected_out WHERE hop_count >= 3")
    )
    n_3hop_pool = int(
        fetch_one(
            conn,
            "SELECT COUNT(*) FROM all_scored WHERE hop_count >= 3 AND qa_filter_bucket IN ('strong_candidate','maybe_candidate')",
        )
    )

    top_pat_ret = fetch_all(
        conn,
        """
        SELECT relationship_pattern, COUNT(*)::BIGINT AS n
        FROM selected_out
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 30
        """,
    )
    top_pat_excl = fetch_all(
        conn,
        """
        SELECT relationship_pattern, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 30
        """,
    )
    top_mid_ret = fetch_all(
        conn,
        """
        SELECT node_b, COUNT(*)::BIGINT AS n
        FROM selected_out
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 25
        """,
    )
    top_mid_excl = fetch_all(
        conn,
        """
        SELECT node_b, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy' AND generic_middle_hit = 1
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 25
        """,
    )

    ex_retained = fetch_all(
        conn,
        "SELECT * FROM selected_out ORDER BY qa_candidate_score DESC, hash(path_id) LIMIT 30"
    )
    ex_excl = fetch_all(
        conn,
        """
        SELECT path_id, hop_count, path_scope, relationship_pattern, node_b, rel_1, rel_2,
               qa_candidate_score, qa_filter_bucket, generic_middle_hit, has_noisy_relation, disclose_heavy_pattern,
               evidence_ok, meta_ok
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy'
        ORDER BY qa_candidate_score DESC, hash(path_id)
        LIMIT 30
        """
    )

    pat_retained_counts = fetch_all(
        conn,
        """
        SELECT relationship_pattern, COUNT(*)::BIGINT AS n
        FROM selected_out
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 60
        """,
    )
    pat_excluded_counts = fetch_all(
        conn,
        """
        SELECT relationship_pattern, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 60
        """,
    )
    mid_retained_counts = fetch_all(
        conn,
        """
        SELECT node_b, COUNT(*)::BIGINT AS n
        FROM selected_out
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 60
        """,
    )
    mid_excluded_weak = fetch_all(
        conn,
        """
        SELECT node_b, COUNT(*)::BIGINT AS n
        FROM all_scored
        WHERE qa_filter_bucket = 'weak_or_noisy'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 60
        """,
    )
    hop_retained_excluded = fetch_all(
        conn,
        """
        SELECT hop_count, qa_filter_bucket, COUNT(*)::BIGINT AS n
        FROM all_scored
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
    )

    # Review sample CSV
    samp = fetch_all(
        conn,
        """
        SELECT * FROM selected_out
        ORDER BY hash(path_id)
        LIMIT 80
        """
    )
    sdf = pandas.DataFrame(samp)
    if not sdf.empty:
        for c in ("manual_review_notes", "manual_ok_pilot", "manual_reviewer"):
            if c not in sdf.columns:
                sdf[c] = ""
    sdf.to_csv(out_csv, index=False)

    cross_frac = 0.0
    if n_out:
        cross_frac = float(
            fetch_one(
                conn,
                "SELECT SUM(CASE WHEN path_scope = 'cross_ticker' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) FROM selected_out",
            )
        )

    pilot_3hop_ok = n_3hop_retained >= 15

    generated = datetime.now(timezone.utc).isoformat()
    report = {
        "generated_at_utc": generated,
        "documentation": {
            "generic_middle_list": "First-pass QA pilot filter only; not a universal KG blacklist.",
            "noisy_relations_excluded": sorted(NOISY_RELATIONS_EXACT),
            "preferred_patterns": PREFERRED_PATTERNS,
        },
        "inputs": {
            "candidate_paths_2hop": str(p2),
            "candidate_paths_3hop": str(p3) if p3.is_file() else None,
            "nodes": str(nodes_p),
            "chunks": str(chunks_p),
            "manual_review_csv": str(manual_p) if manual_p.is_file() else None,
        },
        "settings": {
            "min_chunk_chars": int(args.min_chunk_chars),
            "output_cap": cap,
            "max_cross_ticker_fraction_enforced": MAX_CROSS_FRAC,
            "manual_labeled_rows_used": n_labeled,
            "manual_pattern_penalties_applied": manual_pattern_penalty,
            "patterns_flagged_from_manual_no": dict(pat_no.most_common(15)),
            "patterns_from_manual_yes_maybe": dict(pat_yes.most_common(10)),
        },
        "counts": {
            "input_2hop": n_input_2,
            "input_3hop": n_input_3,
            "all_scored_rows": int(fetch_one(conn, "SELECT COUNT(*) FROM all_scored")),
            "strong_or_maybe_before_cap": n_strong_maybe,
            "output_selected": n_out,
            "output_cross_ticker_fraction": cross_frac,
            "retained_3hop_in_output": n_3hop_retained,
            "strong_maybe_3hop_in_pool": n_3hop_pool,
        },
        "output_scope_distribution": scope_out,
        "output_hop_distribution": hop_out,
        "output_bucket_distribution": bucket_out,
        "retained_by_path_scope_pre_cap": retained_scope,
        "weak_by_path_scope": weak_scope,
        "scope_cross_not_dominated_check": {
            "cross_ticker_fraction_in_output": cross_frac,
            "note": f"Selection orders intra scopes first and caps cross_ticker to ~{MAX_CROSS_FRAC:.0%} of cap.",
        },
        "top_retained_patterns": top_pat_ret,
        "top_excluded_weak_patterns": top_pat_excl,
        "retained_pattern_counts": pat_retained_counts,
        "excluded_weak_pattern_counts": pat_excluded_counts,
        "retained_middle_node_counts": mid_retained_counts,
        "excluded_weak_middle_node_counts": mid_excluded_weak,
        "hop_count_by_bucket_all_scored": hop_retained_excluded,
        "top_retained_middle_nodes": top_mid_ret,
        "top_excluded_generic_middle_nodes": top_mid_excl,
        "examples_retained": ex_retained,
        "examples_excluded_weak": ex_excl,
        "pilot_recommendation": {
            "three_hop_sufficient_for_pilot": pilot_3hop_ok,
            "three_hop_note": f"{n_3hop_retained} 3-hop rows in output; target ~15+ for small 3-hop pilot slice."
            if n_input_3
            else "No 3-hop input file; 2-hop-only pilot.",
            "suggested_question_split": "Aim 40–60 total questions: ~70–80% from strong_candidate intra_source_file/intra_ticker, "
            "~10–15% maybe_candidate cross-ticker only if middle is specific, remainder 3-hop if available.",
        },
    }

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    md = [
        "# Question candidate path filter report",
        "",
        f"- Generated (UTC): `{generated}`",
        "- **Raw candidate parquets are unchanged.** Output is a new filtered artifact only.",
        "",
        "## Counts",
        "",
        f"- Input 2-hop paths: **{n_input_2:,}**",
        f"- Input 3-hop paths: **{n_input_3:,}**",
        f"- Output (strong + maybe, capped): **{n_out:,}** (cap **{cap}**)",
        f"- Strong/maybe pool before ordering/cap: **{n_strong_maybe:,}**",
        f"- **Cross-ticker share in output:** {cross_frac:.1%}",
        "",
        "### Output scope distribution",
        "",
    ]
    for r in scope_out:
        md.append(f"- `{r.get('path_scope')}`: **{int(r.get('n') or 0):,}**")
    md.extend(["", "### Hop count (output)", ""])
    for r in hop_out:
        md.append(f"- `hop_count={r.get('hop_count')}`: **{int(r.get('n') or 0):,}**")
    md.extend(
        [
            "",
            f"- **3-hop in output:** {n_3hop_retained} (strong/maybe 3-hop in full scored pool: {n_3hop_pool})",
            f"- **3-hop sufficient for pilot?** {'yes' if pilot_3hop_ok else 'marginal — mine or relax filters slightly for more 3-hop'}",
            "",
            "## Manual review integration",
            "",
            f"- Labeled rows read from CSV: **{n_labeled}**",
            f"- Pattern penalties from repeated manual **no** (≥2): **{len(manual_pattern_penalty)}** patterns",
            "",
            "## Retained vs excluded — relationship patterns (top 20 each)",
            "",
            "### Retained in output",
            "",
        ]
    )
    for r in pat_retained_counts[:20]:
        md.append(f"- `{r.get('relationship_pattern')}`: **{int(r.get('n') or 0):,}**")
    md.extend(["", "### Excluded (weak_or_noisy)", ""])
    for r in pat_excluded_counts[:20]:
        md.append(f"- `{r.get('relationship_pattern')}`: **{int(r.get('n') or 0):,}**")
    md.extend(["", "## Retained vs excluded — middle nodes (top 15 each)", "", "### Retained", ""])
    for r in mid_retained_counts[:15]:
        md.append(f"- `{r.get('node_b')}`: **{int(r.get('n') or 0):,}**")
    md.extend(["", "### Excluded (weak bucket)", ""])
    for r in mid_excluded_weak[:15]:
        md.append(f"- `{r.get('node_b')}`: **{int(r.get('n') or 0):,}**")
    md.extend(
        [
            "",
            "## Pilot question split recommendation",
            "",
            report["pilot_recommendation"]["suggested_question_split"],
            "",
            "## Example retained (30)",
            "",
        ]
    )
    for r in ex_retained[:10]:
        md.append(
            f"- `{r.get('path_id')}` | {r.get('path_scope')} | `{r.get('relationship_pattern')}` | "
            f"score={r.get('qa_candidate_score'):.1f} | {r.get('node_b')}"
        )
    md.append("- *(see JSON for full 30)*")
    md.extend(["", "## Example excluded weak (30)", ""])
    for r in ex_excl[:10]:
        md.append(
            f"- `{r.get('path_id')}` | {r.get('path_scope')} | `{r.get('relationship_pattern')}` | "
            f"bucket={r.get('qa_filter_bucket')} | noisy={r.get('has_noisy_relation')} | "
            f"generic_mid={r.get('generic_middle_hit')}"
        )
    out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {out_pq} ({n_out:,} rows)")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
