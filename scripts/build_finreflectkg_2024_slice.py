#!/usr/bin/env python3
"""
Materialize the 2024 filing-grounded slice from domyn/FinReflectKG (HF parquet cache).

Uses DuckDB over parquet with union_by_name=true. No retrieval, indexing, path mining, or eval.

Outputs:
  - data/processed/finreflectkg_2024/triples_2024.parquet
  - data/processed/finreflectkg_2024/chunks_2024.parquet
  - data/processed/finreflectkg_2024/edges_2024.parquet
  - data/processed/finreflectkg_2024/nodes_2024.parquet
  - artifacts/reports/finreflectkg_2024_build_report.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


duckdb = _require("duckdb")
huggingface_hub = _require("huggingface_hub")

EXPECTED_TRIPLE_COLUMNS = [
    "triplet_id",
    "entity",
    "entity_type",
    "relationship",
    "target",
    "target_type",
    "start_date",
    "end_date",
    "extraction_type",
    "ticker",
    "year",
    "source_file",
    "page_id",
    "chunk_id",
    "chunk_text",
]

IMPORTANT_FIELDS_MISSINGNESS = [
    "triplet_id",
    "entity",
    "entity_type",
    "relationship",
    "target",
    "target_type",
    "ticker",
    "year",
    "source_file",
    "page_id",
    "chunk_id",
    "chunk_text",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FinReflectKG 2024 materialized slice")
    p.add_argument("--dataset", default="domyn/FinReflectKG")
    p.add_argument("--revision", default=None)
    p.add_argument("--cache-dir", default=None, help="HF hub cache_dir for snapshot_download")
    p.add_argument(
        "--out-dir",
        default="data/processed/finreflectkg_2024",
        help="Directory for triples/chunks/edges/nodes parquet",
    )
    p.add_argument(
        "--report-json",
        default="artifacts/reports/finreflectkg_2024_build_report.json",
    )
    p.add_argument(
        "--report-md",
        default="artifacts/reports/finreflectkg_2024_build_report.md",
    )
    return p.parse_args()


def snapshot_parquet_glob(
    dataset: str, revision: str | None, cache_dir: str | None
) -> tuple[str, list[str], str]:
    local_dir = huggingface_hub.snapshot_download(
        repo_id=dataset,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["*.parquet"],
        cache_dir=cache_dir,
    )
    parquet_files = [str(p) for p in Path(local_dir).rglob("*.parquet")]
    if not parquet_files:
        raise SystemExit(f"No parquet files found for dataset {dataset}.")
    parquet_glob = str(Path(local_dir) / "**" / "*.parquet").replace("\\", "/")
    return local_dir, parquet_files, parquet_glob


def fetch_rows(conn: Any, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [{cols[i]: row[i] for i in range(len(cols))} for row in cur.fetchall()]


def fetch_one(conn: Any, sql: str, params: list[Any] | None = None) -> Any:
    rows = conn.execute(sql, params or []).fetchall()
    return rows[0][0] if rows else None


def main() -> None:
    args = parse_args()
    snapshot_dir, parquet_files, parquet_glob = snapshot_parquet_glob(
        args.dataset, args.revision, args.cache_dir
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    triples_path = out_dir / "triples_2024.parquet"
    chunks_path = out_dir / "chunks_2024.parquet"
    edges_path = out_dir / "edges_2024.parquet"
    nodes_path = out_dir / "nodes_2024.parquet"

    report_json = Path(args.report_json)
    report_md = Path(args.report_md)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []

    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA enable_progress_bar=false")

    kg_view = (
        f"read_parquet('{parquet_glob}', union_by_name=true, filename=true)"
    )
    conn.execute(f"CREATE OR REPLACE VIEW kg AS SELECT * FROM {kg_view}")

    cols = [r["column_name"] for r in fetch_rows(conn, "DESCRIBE SELECT * FROM kg")]
    colset = set(cols)
    if "year" not in colset:
        raise SystemExit("Source data has no 'year' column; cannot build 2024 slice.")

    triple_select_cols = [c for c in EXPECTED_TRIPLE_COLUMNS if c in colset]
    missing_expected = [c for c in EXPECTED_TRIPLE_COLUMNS if c not in colset]
    for m in missing_expected:
        warnings.append(f"Expected triple column missing from source (omitted from triples): {m}")

    select_list = ", ".join(triple_select_cols)
    year_filter = "TRY_CAST(year AS INTEGER) = 2024"

    # 1) Triples — single scan of HF parquet
    conn.execute(
        f"""
        COPY (
            SELECT {select_list}
            FROM kg
            WHERE {year_filter}
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
        [str(triples_path)],
    )

    triples_abs = str(triples_path.resolve()).replace("\\", "/")
    conn.execute(
        f"""
        CREATE OR REPLACE VIEW t2024 AS
        SELECT * FROM read_parquet('{triples_abs}')
        """
    )

    tcols = [r["column_name"] for r in fetch_rows(conn, "DESCRIBE SELECT * FROM t2024")]
    has_rel = "relationship" in tcols
    has_entity = "entity" in tcols
    has_target = "target" in tcols
    if not has_entity or not has_target:
        raise SystemExit(
            "Triples artifact requires 'entity' and 'target' columns for edges/nodes; "
            f"entity={has_entity}, target={has_target}."
        )

    rel_count_expr = (
        "COUNT(DISTINCT relationship)" if has_rel else "CAST(NULL AS BIGINT)"
    )
    if not has_rel:
        warnings.append("Column 'relationship' missing; chunks.relationship_count set NULL.")

    has_chunk_text = "chunk_text" in tcols
    if not has_chunk_text:
        warnings.append("Column 'chunk_text' missing; chunks.chunk_text set NULL.")

    chunk_text_sel = "arbitrary(chunk_text) AS chunk_text" if has_chunk_text else "CAST(NULL AS VARCHAR) AS chunk_text"

    # chunk_key and dedupe
    conn.execute(
        f"""
        COPY (
            SELECT
                CONCAT_WS('|',
                    CAST(ticker AS VARCHAR),
                    CAST(TRY_CAST(year AS INTEGER) AS VARCHAR),
                    CAST(source_file AS VARCHAR),
                    CAST(page_id AS VARCHAR),
                    CAST(chunk_id AS VARCHAR)
                ) AS chunk_key,
                ticker,
                TRY_CAST(year AS INTEGER) AS year,
                source_file,
                page_id,
                chunk_id,
                {chunk_text_sel},
                COUNT(*) AS triplet_count,
                {rel_count_expr} AS relationship_count
            FROM t2024
            GROUP BY ticker, year, source_file, page_id, chunk_id
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
        [str(chunks_path)],
    )

    has_triplet_id = "triplet_id" in tcols
    if not has_triplet_id:
        warnings.append("Column 'triplet_id' missing; edge_id uses hash fallback only.")

    if has_triplet_id:
        edge_id_sql = """
            CASE
                WHEN triplet_id IS NOT NULL AND CAST(triplet_id AS VARCHAR) <> ''
                    THEN 't_' || REPLACE(CAST(triplet_id AS VARCHAR), '|', '_')
                ELSE 'h_' || md5(
                    CONCAT_WS('||',
                        CAST(entity AS VARCHAR),
                        CAST(relationship AS VARCHAR),
                        CAST(target AS VARCHAR),
                        CAST(ticker AS VARCHAR),
                        CAST(source_file AS VARCHAR),
                        CAST(page_id AS VARCHAR),
                        CAST(chunk_id AS VARCHAR)
                    )
                )
            END
        """
        triplet_sel = "triplet_id"
    else:
        edge_id_sql = """
            'h_' || md5(
                CONCAT_WS('||',
                    CAST(entity AS VARCHAR),
                    CAST(relationship AS VARCHAR),
                    CAST(target AS VARCHAR),
                    CAST(ticker AS VARCHAR),
                    CAST(source_file AS VARCHAR),
                    CAST(page_id AS VARCHAR),
                    CAST(chunk_id AS VARCHAR)
                )
            )
        """
        triplet_sel = "CAST(NULL AS VARCHAR) AS triplet_id"

    conn.execute(
        f"""
        COPY (
            SELECT
                {edge_id_sql.strip()} AS edge_id,
                {triplet_sel},
                CAST(entity AS VARCHAR) AS source_node,
                CAST(entity_type AS VARCHAR) AS source_type,
                CAST(relationship AS VARCHAR) AS relationship,
                CAST(target AS VARCHAR) AS target_node,
                CAST(target_type AS VARCHAR) AS target_type,
                ticker,
                TRY_CAST(year AS INTEGER) AS year,
                source_file,
                page_id,
                chunk_id,
                CONCAT_WS('|',
                    CAST(ticker AS VARCHAR),
                    CAST(TRY_CAST(year AS INTEGER) AS VARCHAR),
                    CAST(source_file AS VARCHAR),
                    CAST(page_id AS VARCHAR),
                    CAST(chunk_id AS VARCHAR)
                ) AS chunk_key
            FROM t2024
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
        [str(edges_path)],
    )

    # Nodes: endpoints union + degrees + type list
    conn.execute(
        f"""
        COPY (
            WITH base AS (SELECT * FROM t2024),
            out_d AS (
                SELECT CAST(entity AS VARCHAR) AS node_name, COUNT(*)::BIGINT AS out_degree
                FROM base
                WHERE entity IS NOT NULL
                GROUP BY 1
            ),
            in_d AS (
                SELECT CAST(target AS VARCHAR) AS node_name, COUNT(*)::BIGINT AS in_degree
                FROM base
                WHERE target IS NOT NULL
                GROUP BY 1
            ),
            endpoints AS (
                SELECT CAST(entity AS VARCHAR) AS node_name,
                       CAST(entity_type AS VARCHAR) AS typ,
                       ticker,
                       CAST(relationship AS VARCHAR) AS rel
                FROM base
                WHERE entity IS NOT NULL
                UNION ALL
                SELECT CAST(target AS VARCHAR),
                       CAST(target_type AS VARCHAR),
                       ticker,
                       CAST(relationship AS VARCHAR)
                FROM base
                WHERE target IS NOT NULL
            ),
            type_agg AS (
                SELECT
                    node_name,
                    string_agg(typ, '|' ORDER BY typ) AS observed_types
                FROM (
                    SELECT DISTINCT
                        node_name,
                        CAST(typ AS VARCHAR) AS typ
                    FROM endpoints
                    WHERE typ IS NOT NULL AND CAST(typ AS VARCHAR) <> ''
                ) u
                GROUP BY node_name
            ),
            ticker_agg AS (
                SELECT node_name, COUNT(DISTINCT ticker)::BIGINT AS ticker_count
                FROM endpoints
                WHERE ticker IS NOT NULL
                GROUP BY node_name
            ),
            rel_agg AS (
                SELECT node_name, COUNT(DISTINCT rel)::BIGINT AS relationship_count
                FROM endpoints
                WHERE rel IS NOT NULL
                GROUP BY node_name
            ),
            names AS (
                SELECT node_name FROM out_d
                UNION
                SELECT node_name FROM in_d
            )
            SELECT
                md5(lower(trim(n.node_name))) AS node_id,
                n.node_name AS node_name,
                ta.observed_types,
                COALESCE(o.out_degree, 0::BIGINT) AS out_degree,
                COALESCE(i.in_degree, 0::BIGINT) AS in_degree,
                COALESCE(o.out_degree, 0::BIGINT) + COALESCE(i.in_degree, 0::BIGINT) AS total_degree,
                COALESCE(tk.ticker_count, 0::BIGINT) AS ticker_count,
                COALESCE(r.relationship_count, 0::BIGINT) AS relationship_count
            FROM names n
            LEFT JOIN out_d o ON n.node_name = o.node_name
            LEFT JOIN in_d i ON n.node_name = i.node_name
            LEFT JOIN type_agg ta ON n.node_name = ta.node_name
            LEFT JOIN ticker_agg tk ON n.node_name = tk.node_name
            LEFT JOIN rel_agg r ON n.node_name = r.node_name
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
        [str(nodes_path)],
    )

    # --- Report aggregates (read materialized files only; small fetches)
    def count_parquet(path: Path) -> int:
        return int(
            fetch_one(
                conn,
                "SELECT COUNT(*) FROM read_parquet(?)",
                [str(path.resolve())],
            )
        )

    row_triples = count_parquet(triples_path)
    row_chunks = count_parquet(chunks_path)
    row_edges = count_parquet(edges_path)
    row_nodes = count_parquet(nodes_path)

    chunks_abs = str(chunks_path.resolve()).replace("\\", "/")
    edges_abs = str(edges_path.resolve()).replace("\\", "/")
    nodes_abs = str(nodes_path.resolve()).replace("\\", "/")

    unique_tickers = int(
        fetch_one(conn, f"SELECT COUNT(DISTINCT ticker) FROM read_parquet('{triples_abs}')")
    )
    unique_source_files = int(
        fetch_one(
            conn,
            f"SELECT COUNT(DISTINCT source_file) FROM read_parquet('{triples_abs}')",
        )
    )
    unique_chunks = int(
        fetch_one(conn, f"SELECT COUNT(*) FROM read_parquet('{chunks_abs}')")
    )
    unique_nodes = int(
        fetch_one(conn, f"SELECT COUNT(*) FROM read_parquet('{nodes_abs}')")
    )
    unique_edges = int(
        fetch_one(conn, f"SELECT COUNT(DISTINCT edge_id) FROM read_parquet('{edges_abs}')")
    )
    unique_triplets = int(
        fetch_one(
            conn,
            f"SELECT COUNT(DISTINCT triplet_id) FROM read_parquet('{triples_abs}') WHERE triplet_id IS NOT NULL",
        )
        if has_triplet_id
        else row_triples
    )

    if has_rel:
        top_rel = fetch_rows(
            conn,
            f"""
            SELECT CAST(relationship AS VARCHAR) AS value, COUNT(*)::BIGINT AS count
            FROM read_parquet('{triples_abs}')
            WHERE relationship IS NOT NULL
            GROUP BY 1
            ORDER BY count DESC, value ASC
            LIMIT 30
            """,
        )
    else:
        top_rel = []
        warnings.append("Column 'relationship' missing; top relationships omitted.")

    top_nodes_degree = fetch_rows(
        conn,
        f"""
        SELECT node_name, total_degree
        FROM read_parquet('{nodes_abs}')
        ORDER BY total_degree DESC, node_name ASC
        LIMIT 30
        """,
    )

    missingness: list[dict[str, Any]] = []
    for field in IMPORTANT_FIELDS_MISSINGNESS:
        if field not in tcols:
            missingness.append(
                {"column": field, "present": False, "note": "column absent from triples artifact"}
            )
            continue
        stats = fetch_rows(
            conn,
            f"""
            SELECT
                COUNT(*)::BIGINT AS total_rows,
                SUM(
                    CASE
                        WHEN {field} IS NULL THEN 1
                        WHEN CAST({field} AS VARCHAR) = '' THEN 1
                        ELSE 0
                    END
                )::BIGINT AS missing_rows
            FROM read_parquet('{triples_abs}')
            """,
        )[0]
        tr = int(stats["total_rows"] or 0)
        mr = int(stats["missing_rows"] or 0)
        missingness.append(
            {
                "column": field,
                "present": True,
                "total_rows": tr,
                "missing_rows": mr,
                "missing_rate": (mr / tr) if tr else None,
            }
        )

    disk_bytes = sum(os.path.getsize(p) for p in [triples_path, chunks_path, edges_path, nodes_path])

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_confirmation": {
            "retrieval_built": False,
            "vector_index_built": False,
            "question_generation": False,
            "path_mining_or_enumeration": False,
            "evaluation_run": False,
            "all_year_artifacts": False,
            "global_multi_hop_enumeration": False,
            "note": "This script only materializes the 2024 parquet slice and summary stats.",
        },
        "input": {
            "dataset": args.dataset,
            "revision": args.revision,
            "snapshot_dir": snapshot_dir,
            "parquet_glob_used_in_sql": parquet_glob,
            "num_source_parquet_files": len(parquet_files),
            "parquet_files_sample": parquet_files[:15],
        },
        "outputs": {
            "triples_2024": str(triples_path.resolve()),
            "chunks_2024": str(chunks_path.resolve()),
            "edges_2024": str(edges_path.resolve()),
            "nodes_2024": str(nodes_path.resolve()),
            "output_total_bytes": disk_bytes,
        },
        "triples_columns_written": triple_select_cols,
        "triples_columns_missing_from_source": missing_expected,
        "row_counts": {
            "triples_2024": row_triples,
            "chunks_2024": row_chunks,
            "edges_2024": row_edges,
            "nodes_2024": row_nodes,
        },
        "uniques": {
            "tickers": unique_tickers,
            "source_files": unique_source_files,
            "chunks": unique_chunks,
            "nodes": unique_nodes,
            "distinct_edge_ids": unique_edges,
            "distinct_nonnull_triplet_ids": unique_triplets if has_triplet_id else None,
        },
        "top_30_relationships_2024": top_rel,
        "top_30_nodes_by_total_degree": top_nodes_degree,
        "missingness_triples_2024": missingness,
        "warnings": warnings,
    }

    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    md_lines = [
        "# FinReflectKG 2024 slice build report",
        "",
        f"- Generated at (UTC): `{report['generated_at_utc']}`",
        f"- Dataset: `{args.dataset}`",
        f"- Input parquet glob: `{parquet_glob}`",
        f"- Source parquet files: `{len(parquet_files)}`",
        "",
        "## Scope confirmation",
        "",
        "- **Retrieval / vector indexes / question generation / path mining / evaluation:** not performed.",
        "- **All-year artifacts:** not built.",
        "- **Global 2-hop/3-hop enumeration:** not performed.",
        "",
        "## Outputs",
        "",
        f"- `triples_2024`: `{triples_path.resolve()}` — rows: **{row_triples:,}**",
        f"- `chunks_2024`: `{chunks_path.resolve()}` — rows: **{row_chunks:,}**",
        f"- `edges_2024`: `{edges_path.resolve()}` — rows: **{row_edges:,}**",
        f"- `nodes_2024`: `{nodes_path.resolve()}` — rows: **{row_nodes:,}**",
        f"- Combined output size on disk: **{disk_bytes:,}** bytes",
        "",
        "## Uniques (from triples / chunks / nodes)",
        "",
        f"- Unique tickers: **{unique_tickers:,}**",
        f"- Unique source files: **{unique_source_files:,}**",
        f"- Unique chunks (deduped): **{unique_chunks:,}**",
        f"- Unique nodes: **{unique_nodes:,}**",
        f"- Distinct edge IDs: **{unique_edges:,}**",
        "",
        "## Top 30 relationships (triples)",
        "",
    ]
    for r in top_rel:
        md_lines.append(f"- `{r.get('value')}`: **{int(r.get('count') or 0):,}**")
    md_lines.extend(["", "## Top 30 nodes by total degree", ""])
    for r in top_nodes_degree:
        md_lines.append(
            f"- `{r.get('node_name')}`: **{int(r.get('total_degree') or 0):,}**"
        )
    md_lines.extend(["", "## Missingness (triples)", ""])
    for m in missingness:
        if not m.get("present"):
            md_lines.append(f"- `{m.get('column')}`: *absent from artifact*")
            continue
        rate = m.get("missing_rate")
        pct = "N/A" if rate is None else f"{float(rate) * 100:.2f}%"
        md_lines.append(
            f"- `{m.get('column')}`: {m.get('missing_rows'):,} / {m.get('total_rows'):,} ({pct})"
        )

    if missing_expected or warnings:
        md_lines.extend(["", "## Warnings", ""])
        for m in missing_expected:
            md_lines.append(f"- Missing source column (omitted from triples): `{m}`")
        for w in warnings:
            md_lines.append(f"- {w}")

    md_lines.extend(
        [
            "",
            "## 2024 all-company slice",
            "",
            "Active experiment corpus remains **all rows with filing metadata year == 2024** (no company subset).",
            "",
        ]
    )
    report_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote {triples_path}")
    print(f"Wrote {chunks_path}")
    print(f"Wrote {edges_path}")
    print(f"Wrote {nodes_path}")
    print(f"Wrote {report_json}")
    print(f"Wrote {report_md}")


if __name__ == "__main__":
    main()
