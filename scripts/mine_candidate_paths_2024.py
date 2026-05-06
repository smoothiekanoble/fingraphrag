#!/usr/bin/env python3
"""
Mine bounded, sampled 2-hop (and optional 3-hop) candidate paths from 2024 slice artifacts.

Uses DuckDB only on parquet inputs. No global enumeration, no eval questions, no retrieval/LLM.

Inputs:
  - data/processed/finreflectkg_2024/edges_2024.parquet
  - data/processed/finreflectkg_2024/nodes_2024.parquet
  - data/processed/finreflectkg_2024/chunks_2024.parquet
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


duckdb = _require("duckdb")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mine candidate paths (2024 slice, bounded)")
    p.add_argument(
        "--edges",
        default="data/processed/finreflectkg_2024/edges_2024.parquet",
    )
    p.add_argument(
        "--nodes",
        default="data/processed/finreflectkg_2024/nodes_2024.parquet",
    )
    p.add_argument(
        "--chunks",
        default="data/processed/finreflectkg_2024/chunks_2024.parquet",
    )
    p.add_argument(
        "--out-dir",
        default="data/processed/finreflectkg_2024",
    )
    p.add_argument(
        "--report-json",
        default="artifacts/reports/candidate_path_mining_report.json",
    )
    p.add_argument(
        "--report-md",
        default="artifacts/reports/candidate_path_mining_report.md",
    )
    p.add_argument("--max-middle-node-total-degree", type=int, default=500)
    p.add_argument("--max-endpoint-total-degree", type=int, default=5000)
    p.add_argument("--max-paths-per-ticker", type=int, default=200)
    p.add_argument("--max-paths-per-rel-pattern", type=int, default=500)
    p.add_argument(
        "--exclude-top-middle-nodes",
        type=int,
        default=50,
        help="Exclude these top-degree node_names from serving as middle node (node_b).",
    )
    p.add_argument(
        "--max-paths-with-discloses",
        type=int,
        default=2000,
        help="Cap paths where rel_1 or rel_2 is 'discloses' (after degree/chunk filters).",
    )
    p.add_argument(
        "--max-2hop-output",
        type=int,
        default=100_000,
        help="Hard ceiling on 2-hop paths written (safety).",
    )
    p.add_argument(
        "--enable-3hop-sample",
        action="store_true",
        help="If set, write a small bounded 3-hop sample parquet.",
    )
    p.add_argument(
        "--threehop-max-seed-paths",
        type=int,
        default=8_000,
        dest="threehop_max_seed_paths",
        help="Max 2-hop paths used as seeds for 3-hop extension.",
    )
    p.add_argument(
        "--threehop-max-output",
        type=int,
        default=5_000,
        dest="threehop_max_output",
        help="Max rows in 3-hop sample parquet.",
    )
    p.add_argument(
        "--deterministic-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use hash-based ordering for sampling ties (default: true).",
    )
    return p.parse_args()


def sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def fetch_all(conn: Any, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [{cols[i]: row[i] for i in range(len(cols))} for row in cur.fetchall()]


def fetch_one(conn: Any, sql: str, params: list[Any] | None = None) -> Any:
    rows = conn.execute(sql, params or []).fetchall()
    return rows[0][0] if rows else None


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    edges_p = (root / args.edges).resolve()
    nodes_p = (root / args.nodes).resolve()
    chunks_p = (root / args.chunks).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_2hop = out_dir / "candidate_paths_2hop.parquet"
    out_3hop = out_dir / "candidate_paths_3hop_sample.parquet"
    report_json = (root / args.report_json).resolve()
    report_md = (root / args.report_md).resolve()
    report_json.parent.mkdir(parents=True, exist_ok=True)

    for p in (edges_p, nodes_p, chunks_p):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")

    edges_sql = sql_path(edges_p)
    nodes_sql = sql_path(nodes_p)
    chunks_sql = sql_path(chunks_p)

    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA enable_progress_bar=false")

    ord_expr = (
        "hash(concat_ws('||', CAST(edge_id_1 AS VARCHAR), CAST(edge_id_2 AS VARCHAR)))"
        if args.deterministic_order
        else "random()"
    )

    chunk_and_valid_fragment = f"""
    chunk_keys AS (
        SELECT DISTINCT chunk_key FROM read_parquet('{chunks_sql}')
        WHERE chunk_key IS NOT NULL AND CAST(chunk_key AS VARCHAR) <> ''
    ),
    valid_edges AS (
        SELECT *
        FROM read_parquet('{edges_sql}') e
        WHERE e.source_node IS NOT NULL AND CAST(e.source_node AS VARCHAR) <> ''
          AND e.relationship IS NOT NULL AND CAST(e.relationship AS VARCHAR) <> ''
          AND e.target_node IS NOT NULL AND CAST(e.target_node AS VARCHAR) <> ''
          AND e.ticker IS NOT NULL AND CAST(e.ticker AS VARCHAR) <> ''
          AND e.year IS NOT NULL
          AND e.source_file IS NOT NULL AND CAST(e.source_file AS VARCHAR) <> ''
          AND e.chunk_key IS NOT NULL AND CAST(e.chunk_key AS VARCHAR) <> ''
          AND EXISTS (SELECT 1 FROM chunk_keys ck WHERE ck.chunk_key = e.chunk_key)
    )"""

    edges_considered = int(
        fetch_one(
            conn,
            f"""
            WITH {chunk_and_valid_fragment}
            SELECT COUNT(*) FROM valid_edges
            """,
        )
    )

    nodes_in_table = int(
        fetch_one(conn, f"SELECT COUNT(*) FROM read_parquet('{nodes_sql}')")
    )

    excluded_middles = fetch_all(
        conn,
        f"""
        SELECT node_name, total_degree
        FROM read_parquet('{nodes_sql}')
        ORDER BY total_degree DESC NULLS LAST, node_name ASC
        LIMIT {int(args.exclude_top_middle_nodes)}
        """,
    )
    excluded_names = [r["node_name"] for r in excluded_middles]
    if excluded_names:
        excluded_list_sql = ", ".join(
            "'" + str(x).replace("'", "''") + "'" for x in excluded_names
        )
        middle_exclude_sql = f"AND n.node_name NOT IN ({excluded_list_sql})"
    else:
        middle_exclude_sql = ""

    twohop_sql = f"""
    WITH
    {chunk_and_valid_fragment},
    n AS (
        SELECT node_name, total_degree
        FROM read_parquet('{nodes_sql}')
    ),
    allowed_middle AS (
        SELECT n.node_name
        FROM n
        WHERE n.total_degree <= {int(args.max_middle_node_total_degree)}
        {middle_exclude_sql}
    ),
    e1 AS (
        SELECT * FROM valid_edges ve
        WHERE ve.target_node IN (SELECT node_name FROM allowed_middle)
    ),
    e2 AS (
        SELECT * FROM valid_edges ve
        WHERE ve.source_node IN (SELECT node_name FROM allowed_middle)
    ),
    joined AS (
        SELECT
            e1.source_node AS node_a,
            e1.relationship AS rel_1,
            e1.target_node AS node_b,
            e2.relationship AS rel_2,
            e2.target_node AS node_c,
            e1.ticker AS ticker_e1,
            e2.ticker AS ticker_e2,
            e1.source_file AS source_file_e1,
            e2.source_file AS source_file_e2,
            e1.page_id AS page_id_e1,
            e1.chunk_id AS chunk_id_e1,
            e2.page_id AS page_id_e2,
            e2.chunk_id AS chunk_id_e2,
            e1.triplet_id AS triplet_id_1,
            e2.triplet_id AS triplet_id_2,
            e1.chunk_key AS chunk_key_1,
            e2.chunk_key AS chunk_key_2,
            e1.edge_id AS edge_id_1,
            e2.edge_id AS edge_id_2,
            e1.year AS year_e1,
            e2.year AS year_e2,
            concat_ws('|', CAST(e1.relationship AS VARCHAR), CAST(e2.relationship AS VARCHAR))
                AS relationship_pattern,
            CASE
                WHEN e1.ticker = e2.ticker AND e1.source_file = e2.source_file THEN 'intra_source_file'
                WHEN e1.ticker = e2.ticker THEN 'intra_ticker'
                ELSE 'cross_ticker'
            END AS path_scope,
            CASE
                WHEN e1.ticker = e2.ticker THEN CAST(e1.ticker AS VARCHAR)
                ELSE concat_ws('|', CAST(e1.ticker AS VARCHAR), CAST(e2.ticker AS VARCHAR))
            END AS tickers_key,
            CASE
                WHEN e1.source_file = e2.source_file THEN CAST(e1.source_file AS VARCHAR)
                ELSE concat_ws('|', CAST(e1.source_file AS VARCHAR), CAST(e2.source_file AS VARCHAR))
            END AS source_files_key,
            (CAST(e1.relationship AS VARCHAR) = 'discloses'
                OR CAST(e2.relationship AS VARCHAR) = 'discloses') AS has_discloses,
            na.total_degree AS endpoint_a_degree,
            nb.total_degree AS middle_b_degree,
            nc.total_degree AS endpoint_c_degree
        FROM e1
        INNER JOIN e2 ON e1.target_node = e2.source_node
        INNER JOIN n na ON e1.source_node = na.node_name
        INNER JOIN n nb ON e1.target_node = nb.node_name
        INNER JOIN n nc ON e2.target_node = nc.node_name
        WHERE na.total_degree <= {int(args.max_endpoint_total_degree)}
          AND nc.total_degree <= {int(args.max_endpoint_total_degree)}
          AND e1.edge_id <> e2.edge_id
    ),
    scored AS (
        SELECT
            joined.*,
            'h2_' || md5(concat_ws('||',
                CAST(edge_id_1 AS VARCHAR),
                CAST(edge_id_2 AS VARCHAR)
            )) AS path_id,
            2::SMALLINT AS hop_count,
            CASE
                WHEN CAST(rel_1 AS VARCHAR) = 'discloses'
                    AND CAST(rel_2 AS VARCHAR) = 'discloses' THEN 'both_discloses'
                WHEN has_discloses THEN 'contains_discloses'
                ELSE 'no_discloses'
            END AS disclose_bucket,
            json_object(
                'has_discloses', has_discloses,
                'middle_degree_le_cap', middle_b_degree <= {int(args.max_middle_node_total_degree)},
                'endpoints_degree_le_cap',
                    endpoint_a_degree <= {int(args.max_endpoint_total_degree)}
                    AND endpoint_c_degree <= {int(args.max_endpoint_total_degree)},
                'middle_not_in_top_degree_exclusion_list', true,
                'chunk_keys_in_chunks_table', true
            ) AS quality_flags_json
        FROM joined
    ),
    no_disc AS (
        SELECT * FROM scored WHERE NOT has_discloses
    ),
    disc_capped AS (
        SELECT * EXCLUDE (rn_disc) FROM (
            SELECT
                scored.*,
                row_number() OVER (ORDER BY {ord_expr}) AS rn_disc
            FROM scored
            WHERE has_discloses
        ) s
        WHERE rn_disc <= {int(args.max_paths_with_discloses)}
    ),
    union_disclose AS (
        SELECT * FROM no_disc
        UNION ALL BY NAME
        SELECT * FROM disc_capped
    ),
    pattern_capped AS (
        SELECT * EXCLUDE (rn_pat) FROM (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY relationship_pattern
                    ORDER BY has_discloses ASC, {ord_expr}
                ) AS rn_pat
            FROM union_disclose
        ) x
        WHERE rn_pat <= {int(args.max_paths_per_rel_pattern)}
    ),
    ticker_capped AS (
        SELECT * EXCLUDE (rn_tk) FROM (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY ticker_e1
                    ORDER BY has_discloses ASC, {ord_expr}
                ) AS rn_tk
            FROM pattern_capped
        ) y
        WHERE rn_tk <= {int(args.max_paths_per_ticker)}
    ),
    final_limit AS (
        SELECT * EXCLUDE (rn_global) FROM (
            SELECT
                *,
                row_number() OVER (
                    ORDER BY has_discloses ASC, {ord_expr}
                ) AS rn_global
            FROM ticker_capped
        ) z
        WHERE rn_global <= {int(args.max_2hop_output)}
    )
    SELECT
        path_id,
        hop_count,
        tickers_key AS tickers,
        source_files_key AS source_files,
        ticker_e1,
        ticker_e2,
        source_file_e1,
        source_file_e2,
        node_a,
        rel_1,
        node_b,
        rel_2,
        node_c,
        CAST(NULL AS VARCHAR) AS rel_3,
        CAST(NULL AS VARCHAR) AS node_d,
        triplet_id_1,
        triplet_id_2,
        CAST(NULL AS VARCHAR) AS triplet_id_3,
        chunk_key_1,
        chunk_key_2,
        CAST(NULL AS VARCHAR) AS chunk_key_3,
        page_id_e1,
        chunk_id_e1,
        page_id_e2,
        chunk_id_e2,
        CAST(NULL AS VARCHAR) AS page_id_e3,
        CAST(NULL AS VARCHAR) AS chunk_id_e3,
        year_e1,
        year_e2,
        CAST(NULL AS INTEGER) AS year_e3,
        relationship_pattern,
        path_scope,
        has_discloses,
        disclose_bucket,
        endpoint_a_degree,
        middle_b_degree,
        endpoint_c_degree,
        edge_id_1,
        edge_id_2,
        CAST(NULL AS VARCHAR) AS edge_id_3,
        quality_flags_json
    FROM final_limit
    """

    conn.execute(
        f"COPY ({twohop_sql}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
        [str(out_2hop)],
    )

    count_2hop = int(
        fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(out_2hop)])
    )

    count_3hop = 0
    if args.enable_3hop_sample:
        out_2hop_sql = sql_path(out_2hop)
        threehop_body = f"""
        WITH
        {chunk_and_valid_fragment},
        n AS ( SELECT node_name, total_degree FROM read_parquet('{nodes_sql}') ),
        seed2 AS (
            SELECT * FROM read_parquet('{out_2hop_sql}')
            ORDER BY hash(path_id)
            LIMIT {int(args.threehop_max_seed_paths)}
        ),
        j3 AS (
            SELECT
                s.path_id AS path_2hop_id,
                s.node_a,
                s.rel_1,
                s.node_b,
                s.rel_2,
                s.node_c,
                e3.relationship AS rel_3,
                e3.target_node AS node_d,
                s.triplet_id_1,
                s.triplet_id_2,
                e3.triplet_id AS triplet_id_3,
                s.chunk_key_1,
                s.chunk_key_2,
                e3.chunk_key AS chunk_key_3,
                s.ticker_e1,
                s.ticker_e2,
                e3.ticker AS ticker_e3,
                s.source_file_e1,
                s.source_file_e2,
                e3.source_file AS source_file_e3,
                s.page_id_e1,
                s.chunk_id_e1,
                s.page_id_e2,
                s.chunk_id_e2,
                e3.page_id AS page_id_e3,
                e3.chunk_id AS chunk_id_e3,
                s.year_e1,
                s.year_e2,
                e3.year AS year_e3,
                concat_ws('|', s.relationship_pattern, CAST(e3.relationship AS VARCHAR))
                    AS relationship_pattern,
                e3.edge_id AS edge_id_3,
                s.edge_id_1,
                s.edge_id_2,
                nd.total_degree AS endpoint_d_degree
            FROM seed2 s
            INNER JOIN valid_edges e3 ON s.node_c = e3.source_node
            INNER JOIN n nd ON e3.target_node = nd.node_name
            WHERE e3.edge_id <> s.edge_id_1
              AND e3.edge_id <> s.edge_id_2
              AND nd.total_degree <= {int(args.max_endpoint_total_degree)}
        ),
        scored3 AS (
            SELECT
                'h3_' || md5(concat_ws('||', path_2hop_id, CAST(edge_id_3 AS VARCHAR))) AS path_id,
                3::SMALLINT AS hop_count,
                CASE
                    WHEN ticker_e1 = ticker_e2 AND ticker_e2 = ticker_e3 THEN CAST(ticker_e1 AS VARCHAR)
                    WHEN ticker_e1 = ticker_e2 THEN concat_ws('|', CAST(ticker_e1 AS VARCHAR), CAST(ticker_e3 AS VARCHAR))
                    ELSE concat_ws('|', CAST(ticker_e1 AS VARCHAR), CAST(ticker_e2 AS VARCHAR), CAST(ticker_e3 AS VARCHAR))
                END AS tickers,
                CASE
                    WHEN source_file_e1 = source_file_e2 AND source_file_e2 = source_file_e3
                        THEN CAST(source_file_e1 AS VARCHAR)
                    ELSE concat_ws('|',
                        CAST(source_file_e1 AS VARCHAR),
                        CAST(source_file_e2 AS VARCHAR),
                        CAST(source_file_e3 AS VARCHAR))
                END AS source_files,
                ticker_e1,
                ticker_e2,
                ticker_e3,
                source_file_e1,
                source_file_e2,
                source_file_e3,
                node_a,
                rel_1,
                node_b,
                rel_2,
                node_c,
                rel_3,
                node_d,
                triplet_id_1,
                triplet_id_2,
                triplet_id_3,
                chunk_key_1,
                chunk_key_2,
                chunk_key_3,
                page_id_e1,
                chunk_id_e1,
                page_id_e2,
                chunk_id_e2,
                page_id_e3,
                chunk_id_e3,
                year_e1,
                year_e2,
                year_e3,
                relationship_pattern,
                CASE
                    WHEN ticker_e1 = ticker_e2 AND ticker_e2 = ticker_e3
                         AND source_file_e1 = source_file_e2 AND source_file_e2 = source_file_e3
                        THEN 'intra_source_file'
                    WHEN ticker_e1 = ticker_e2 AND ticker_e2 = ticker_e3 THEN 'intra_ticker'
                    ELSE 'cross_ticker'
                END AS path_scope,
                (CAST(rel_1 AS VARCHAR) = 'discloses'
                    OR CAST(rel_2 AS VARCHAR) = 'discloses'
                    OR CAST(rel_3 AS VARCHAR) = 'discloses') AS has_discloses,
                CAST(NULL AS VARCHAR) AS disclose_bucket,
                endpoint_d_degree,
                edge_id_1,
                edge_id_2,
                edge_id_3,
                json_object(
                    'bounded_3hop_sample', true,
                    'seed_2hop_limited', true,
                    'endpoint_d_degree_le_cap',
                        endpoint_d_degree <= {int(args.max_endpoint_total_degree)}
                ) AS quality_flags_json
            FROM j3
        ),
        lim AS (
            SELECT * EXCLUDE (rn) FROM (
                SELECT *, row_number() OVER (ORDER BY hash(path_id)) AS rn
                FROM scored3
            ) t
            WHERE rn <= {int(args.threehop_max_output)}
        )
        SELECT
            path_id,
            hop_count,
            tickers,
            source_files,
            ticker_e1,
            ticker_e2,
            ticker_e3,
            source_file_e1,
            source_file_e2,
            source_file_e3,
            node_a,
            rel_1,
            node_b,
            rel_2,
            node_c,
            rel_3,
            node_d,
            triplet_id_1,
            triplet_id_2,
            triplet_id_3,
            chunk_key_1,
            chunk_key_2,
            chunk_key_3,
            page_id_e1,
            chunk_id_e1,
            page_id_e2,
            chunk_id_e2,
            page_id_e3,
            chunk_id_e3,
            year_e1,
            year_e2,
            year_e3,
            relationship_pattern,
            path_scope,
            has_discloses,
            disclose_bucket,
            CAST(NULL AS BIGINT) AS endpoint_a_degree,
            CAST(NULL AS BIGINT) AS middle_b_degree,
            CAST(NULL AS BIGINT) AS endpoint_c_degree,
            edge_id_1,
            edge_id_2,
            edge_id_3,
            quality_flags_json
        FROM lim
        """

        conn.execute(
            f"COPY ({threehop_body}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(out_3hop)],
        )
        count_3hop = int(
            fetch_one(conn, "SELECT COUNT(*) FROM read_parquet(?)", [str(out_3hop)])
        )
    else:
        out_3hop = None

    out_2hop_q = sql_path(out_2hop)
    pattern_dist = fetch_all(
        conn,
        f"""
        SELECT relationship_pattern, COUNT(*)::BIGINT AS cnt
        FROM read_parquet('{out_2hop_q}')
        GROUP BY 1
        ORDER BY cnt DESC
        LIMIT 50
        """,
    )
    ticker_dist = fetch_all(
        conn,
        f"""
        SELECT ticker_e1 AS ticker, COUNT(*)::BIGINT AS cnt
        FROM read_parquet('{out_2hop_q}')
        GROUP BY 1
        ORDER BY cnt DESC
        LIMIT 50
        """,
    )
    scope_dist = fetch_all(
        conn,
        f"""
        SELECT path_scope, COUNT(*)::BIGINT AS cnt
        FROM read_parquet('{out_2hop_q}')
        GROUP BY 1
        ORDER BY cnt DESC
        """,
    )

    examples = fetch_all(
        conn,
        f"""
        SELECT path_id, hop_count, node_a, rel_1, node_b, rel_2, node_c,
               relationship_pattern, path_scope, tickers, has_discloses
        FROM read_parquet('{out_2hop_q}')
        ORDER BY hash(path_id)
        LIMIT 20
        """,
    )

    disclose_share = float(
        fetch_one(
            conn,
            f"""
            SELECT COALESCE(SUM(CASE WHEN has_discloses THEN 1 ELSE 0 END), 0) * 1.0 / NULLIF(COUNT(*), 0)
            FROM read_parquet('{out_2hop_q}')
            """,
        )
        or 0.0
    )

    uniques_2hop = fetch_all(
        conn,
        f"""
        WITH p AS (SELECT * FROM read_parquet('{out_2hop_q}'))
        SELECT
            (SELECT COUNT(DISTINCT t) FROM (
                SELECT ticker_e1 AS t FROM p WHERE ticker_e1 IS NOT NULL
                UNION
                SELECT ticker_e2 FROM p WHERE ticker_e2 IS NOT NULL
            ) u) AS unique_tickers,
            (SELECT COUNT(DISTINCT s) FROM (
                SELECT source_file_e1 AS s FROM p WHERE source_file_e1 IS NOT NULL
                UNION
                SELECT source_file_e2 FROM p WHERE source_file_e2 IS NOT NULL
            ) u) AS unique_source_files,
            (SELECT COUNT(DISTINCT c) FROM (
                SELECT chunk_key_1 AS c FROM p WHERE chunk_key_1 IS NOT NULL
                UNION
                SELECT chunk_key_2 FROM p WHERE chunk_key_2 IS NOT NULL
            ) u) AS unique_chunk_keys,
            (SELECT COUNT(DISTINCT n) FROM (
                SELECT node_a AS n FROM p WHERE node_a IS NOT NULL
                UNION
                SELECT node_b FROM p WHERE node_b IS NOT NULL
                UNION
                SELECT node_c FROM p WHERE node_c IS NOT NULL
            ) u) AS unique_nodes_in_paths,
            (SELECT COUNT(DISTINCT e) FROM (
                SELECT edge_id_1 AS e FROM p WHERE edge_id_1 IS NOT NULL
                UNION
                SELECT edge_id_2 FROM p WHERE edge_id_2 IS NOT NULL
            ) u) AS unique_edge_ids_in_paths,
            (SELECT COUNT(DISTINCT t) FROM (
                SELECT triplet_id_1 AS t FROM p WHERE triplet_id_1 IS NOT NULL
                UNION
                SELECT triplet_id_2 FROM p WHERE triplet_id_2 IS NOT NULL
            ) u) AS unique_triplet_ids_in_paths
        """,
    )[0]

    warnings: list[str] = []
    top_pat = str(pattern_dist[0]["relationship_pattern"]) if pattern_dist else ""
    if top_pat and (
        top_pat.startswith("discloses|")
        or top_pat.endswith("|discloses")
        or top_pat == "discloses|discloses"
    ):
        warnings.append(
            "Top relationship pattern still involves 'discloses'; consider tightening "
            "--max-paths-with-discloses or --max-paths-per-rel-pattern."
        )
    if disclose_share > 0.25:
        warnings.append(
            f"High share of paths with discloses ({disclose_share:.2%}); review caps."
        )

    noisy_patterns = [
        r["relationship_pattern"]
        for r in pattern_dist
        if "discloses" in str(r.get("relationship_pattern", "")).lower()
    ][:10]

    pattern_dist_3: list[dict[str, Any]] = []
    scope_dist_3: list[dict[str, Any]] = []
    if args.enable_3hop_sample and count_3hop > 0:
        out_3hop_q = sql_path(out_3hop)
        pattern_dist_3 = fetch_all(
            conn,
            f"""
            SELECT relationship_pattern, COUNT(*)::BIGINT AS cnt
            FROM read_parquet('{out_3hop_q}')
            GROUP BY 1
            ORDER BY cnt DESC
            LIMIT 20
            """,
        )
        scope_dist_3 = fetch_all(
            conn,
            f"""
            SELECT path_scope, COUNT(*)::BIGINT AS cnt
            FROM read_parquet('{out_3hop_q}')
            GROUP BY 1
            ORDER BY cnt DESC
            """,
        )

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_confirmation": {
            "global_path_enumeration": False,
            "natural_language_questions": False,
            "retrieval_built": False,
            "vector_indexes": False,
            "llm_calls": False,
            "answer_evaluation": False,
            "old_heuristic_sec_graph": False,
            "old_13_question_set": False,
            "graph_denoising_branch": False,
            "company_subset": False,
            "method": "Bounded joins on filtered edges; middle-node degree cap and top-degree "
            "exclusion; chunk_key semi-join; disclose split + cap; per-pattern and per-ticker "
            "row_number caps; global output ceiling; optional 3-hop from limited 2-hop seeds only.",
        },
        "inputs": {
            "edges": str(edges_p),
            "nodes": str(nodes_p),
            "chunks": str(chunks_p),
        },
        "outputs": {
            "candidate_paths_2hop": str(out_2hop),
            "candidate_paths_3hop_sample": str(out_3hop) if args.enable_3hop_sample else None,
        },
        "settings": {
            "max_middle_node_total_degree": args.max_middle_node_total_degree,
            "max_endpoint_total_degree": args.max_endpoint_total_degree,
            "max_paths_per_ticker": args.max_paths_per_ticker,
            "max_paths_per_rel_pattern": args.max_paths_per_rel_pattern,
            "exclude_top_middle_nodes": args.exclude_top_middle_nodes,
            "max_paths_with_discloses": args.max_paths_with_discloses,
            "max_2hop_output": args.max_2hop_output,
            "enable_3hop_sample": args.enable_3hop_sample,
            "threehop_max_seed_paths": args.threehop_max_seed_paths,
            "threehop_max_output": args.threehop_max_output,
            "deterministic_order": args.deterministic_order,
        },
        "counts": {
            "edges_after_field_and_chunk_filter": edges_considered,
            "nodes_in_nodes_table": nodes_in_table,
            "candidate_paths_2hop": count_2hop,
            "candidate_paths_3hop_sample": count_3hop if args.enable_3hop_sample else 0,
        },
        "excluded_high_degree_middle_nodes": excluded_middles,
        "distribution_relationship_pattern_top_2hop": pattern_dist,
        "distribution_ticker_e1_top_2hop": ticker_dist,
        "distribution_path_scope_2hop": scope_dist,
        "distribution_relationship_pattern_top_3hop": pattern_dist_3,
        "distribution_path_scope_3hop": scope_dist_3,
        "disclose_share_in_final_2hop": disclose_share,
        "uniques_in_candidate_pool_2hop": {
            "unique_tickers": int(uniques_2hop.get("unique_tickers") or 0),
            "unique_source_files": int(uniques_2hop.get("unique_source_files") or 0),
            "unique_chunk_keys": int(uniques_2hop.get("unique_chunk_keys") or 0),
            "unique_nodes": int(uniques_2hop.get("unique_nodes_in_paths") or 0),
            "unique_edge_ids": int(uniques_2hop.get("unique_edge_ids_in_paths") or 0),
            "unique_triplet_ids": int(uniques_2hop.get("unique_triplet_ids_in_paths") or 0),
        },
        "example_paths_2hop": examples,
        "noisy_pattern_notes": {
            "patterns_involving_discloses_top_2hop": noisy_patterns,
        },
        "warnings": warnings,
    }

    report_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    md = [
        "# Candidate path mining report (2024 slice)",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "## Scope confirmation",
        "",
        "- **No global 2-hop/3-hop enumeration.** Mining uses filtered edges, allowed middle nodes, "
        "degree caps, disclose cap, per-relationship-pattern and per-ticker caps, and global ceilings.",
        "- **No NL questions, retrieval, vector indexes, LLM, or answer evaluation.**",
        "",
        "## Inputs / outputs",
        "",
        f"- Edges: `{edges_p}`",
        f"- Nodes: `{nodes_p}`",
        f"- Chunks: `{chunks_p}`",
        f"- **2-hop parquet:** `{out_2hop}` — **{count_2hop:,}** paths",
    ]
    if args.enable_3hop_sample:
        md.append(f"- **3-hop sample parquet:** `{out_3hop}` — **{count_3hop:,}** paths")
    else:
        md.append("- **3-hop sample:** not generated (`--enable-3hop-sample` not set)")

    md.extend(
        [
            "",
            "## Settings",
            "",
            "```json",
            json.dumps(report["settings"], indent=2),
            "```",
            "",
            "## Counts",
            "",
            f"- Edges considered (valid fields + chunk_key in chunks): **{edges_considered:,}**",
            f"- Nodes in table: **{nodes_in_table:,}**",
            f"- Excluded top middle nodes (by degree): **{len(excluded_middles)}**",
            "",
            "## Excluded middle nodes (top degree, sample)",
            "",
        ]
    )
    for row in excluded_middles[:20]:
        md.append(f"- `{row.get('node_name')}` (degree {row.get('total_degree')})")
    if len(excluded_middles) > 20:
        md.append(f"- … and {len(excluded_middles) - 20} more (see JSON).")

    md.extend(
        [
            "",
            "## Relationship pattern distribution — 2-hop (top)",
            "",
        ]
    )
    for r in pattern_dist[:30]:
        md.append(f"- `{r.get('relationship_pattern')}`: **{int(r.get('cnt') or 0):,}**")

    md.extend(["", "## Path scope — 2-hop", ""])
    for r in scope_dist:
        md.append(f"- `{r.get('path_scope')}`: **{int(r.get('cnt') or 0):,}**")

    md.extend(
        [
            "",
            "## Ticker distribution — 2-hop (ticker_e1, top)",
            "",
        ]
    )
    for r in ticker_dist[:25]:
        md.append(f"- `{r.get('ticker')}`: **{int(r.get('cnt') or 0):,}**")

    md.extend(
        [
            "",
            f"- Share of 2-hop paths with any `discloses` edge: **{disclose_share:.2%}**",
            "",
            "## Uniques in 2-hop candidate pool",
            "",
            f"- Unique tickers (union of ticker_e1, ticker_e2): **{int(uniques_2hop.get('unique_tickers') or 0):,}**",
            f"- Unique source files: **{int(uniques_2hop.get('unique_source_files') or 0):,}**",
            f"- Unique chunk keys: **{int(uniques_2hop.get('unique_chunk_keys') or 0):,}**",
            f"- Unique nodes (node_a ∪ node_b ∪ node_c): **{int(uniques_2hop.get('unique_nodes_in_paths') or 0):,}**",
            f"- Unique edge IDs: **{int(uniques_2hop.get('unique_edge_ids_in_paths') or 0):,}**",
            f"- Unique triplet IDs: **{int(uniques_2hop.get('unique_triplet_ids_in_paths') or 0):,}**",
            "",
            "## Example candidate paths (20)",
            "",
        ]
    )
    for ex in examples:
        md.append(
            f"- `{ex.get('path_id')}`: `{ex.get('node_a')}` -[{ex.get('rel_1')}]-> "
            f"`{ex.get('node_b')}` -[{ex.get('rel_2')}]-> `{ex.get('node_c')}` "
            f"(`{ex.get('relationship_pattern')}`, {ex.get('path_scope')}, tickers={ex.get('tickers')})"
        )

    if warnings:
        md.extend(["", "## Warnings", ""])
        for w in warnings:
            md.append(f"- {w}")

    report_md.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {out_2hop} ({count_2hop:,} paths)")
    if args.enable_3hop_sample:
        print(f"Wrote {out_3hop} ({count_3hop:,} paths)")
    print(f"Wrote {report_json}")
    print(f"Wrote {report_md}")


if __name__ == "__main__":
    main()
