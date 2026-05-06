#!/usr/bin/env python3
"""
Inspect domyn/FinReflectKG with memory-conscious, parquet-lazy queries.

Outputs:
  - artifacts/reports/finreflectkg_dataset_inspection.json
  - artifacts/reports/finreflectkg_2024_slice_report.md
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _require(package_name: str):
    try:
        return __import__(package_name)
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency '{package_name}'. Install it and re-run."
        ) from exc


duckdb = _require("duckdb")
huggingface_hub = _require("huggingface_hub")


@dataclass
class ColumnMapping:
    relationship: str | None
    entity_type: str | None
    target_type: str | None
    entity: str | None
    target: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect FinReflectKG dataset")
    parser.add_argument(
        "--dataset",
        default="domyn/FinReflectKG",
        help="Hugging Face dataset repo id",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional dataset revision/branch/tag",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional cache directory for HF snapshot",
    )
    parser.add_argument(
        "--output-json",
        default="artifacts/reports/finreflectkg_dataset_inspection.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--output-md",
        default="artifacts/reports/finreflectkg_2024_slice_report.md",
        help="Output Markdown path",
    )
    parser.add_argument(
        "--unique-list-cap",
        type=int,
        default=5000,
        help="Cap for unique value lists written to outputs",
    )
    return parser.parse_args()


def snapshot_parquet_files(
    dataset: str, revision: str | None, cache_dir: str | None
) -> tuple[str, list[str]]:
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
    return local_dir, parquet_files


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    existing = set(columns)
    for candidate in candidates:
        if candidate in existing:
            return candidate
    return None


def pick_columns(columns: list[str]) -> ColumnMapping:
    return ColumnMapping(
        relationship=first_existing(
            columns, ["relationship", "relation", "predicate", "edge_type"]
        ),
        entity_type=first_existing(
            columns, ["entity_type", "source_type", "head_type"]
        ),
        target_type=first_existing(
            columns, ["target_type", "object_type", "tail_type"]
        ),
        entity=first_existing(
            columns, ["entity", "source_entity", "head", "subject", "source"]
        ),
        target=first_existing(
            columns, ["target", "target_entity", "tail", "object"]
        ),
    )


def fetch_one_value(conn, sql: str, params: list[Any] | None = None) -> Any:
    rows = conn.execute(sql, params or []).fetchall()
    if not rows:
        return None
    return rows[0][0]


def fetch_rows(conn, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params or [])
    colnames = [desc[0] for desc in cur.description]
    out: list[dict[str, Any]] = []
    for row in cur.fetchall():
        out.append({colnames[i]: row[i] for i in range(len(colnames))})
    return out


def safe_year_expr() -> str:
    return "TRY_CAST(year AS INTEGER)"


def missingness_for_column(conn, relation_ref: str, col_name: str) -> dict[str, Any]:
    if not fetch_one_value(
        conn,
        f"""
        SELECT COUNT(*)
        FROM information_schema.columns
        WHERE table_name = 'kg'
          AND column_name = ?
        """,
        [col_name],
    ):
        return {"column": col_name, "present": False}

    stats = fetch_rows(
        conn,
        f"""
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE
                    WHEN {col_name} IS NULL THEN 1
                    WHEN CAST({col_name} AS VARCHAR) = '' THEN 1
                    ELSE 0
                END) AS missing_rows
        FROM {relation_ref}
        """,
    )[0]
    total_rows = int(stats["total_rows"] or 0)
    missing_rows = int(stats["missing_rows"] or 0)
    missing_rate = (missing_rows / total_rows) if total_rows else None
    return {
        "column": col_name,
        "present": True,
        "total_rows": total_rows,
        "missing_rows": missing_rows,
        "missing_rate": missing_rate,
    }


def format_int(n: int | None) -> str:
    if n is None:
        return "N/A"
    return f"{n:,}"


def write_markdown_report(path: str, report: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# FinReflectKG Dataset Inspection")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at_utc']}`")
    lines.append(f"- Dataset: `{report['dataset']}`")
    if report.get("revision"):
        lines.append(f"- Revision: `{report['revision']}`")
    lines.append(f"- Parquet files discovered: `{report['num_parquet_files']}`")
    lines.append("")

    lines.append("## Core Counts")
    lines.append("")
    lines.append(f"- Total row count: `{format_int(report.get('total_row_count'))}`")
    lines.append(f"- Row count where year == 2024: `{format_int(report.get('row_count_2024'))}`")
    lines.append("")

    lines.append("## Available Columns")
    lines.append("")
    for col in report.get("available_columns", []):
        lines.append(f"- `{col}`")
    lines.append("")

    lines.append("## Row Count by Year")
    lines.append("")
    for row in report.get("row_count_by_year", []):
        lines.append(f"- `{row.get('year')}`: `{format_int(row.get('row_count'))}`")
    lines.append("")

    lines.append("## 2024 Slice Uniques")
    lines.append("")
    u = report.get("uniques_2024", {})
    lines.append(f"- Unique tickers: `{format_int(u.get('ticker_count'))}`")
    lines.append(f"- Unique source_files: `{format_int(u.get('source_file_count'))}`")
    lines.append(f"- Unique chunk keys: `{format_int(u.get('chunk_key_count'))}`")
    lines.append("")

    lines.append("## Top 30 Relationship Values (2024)")
    lines.append("")
    for row in report.get("top_relationships_2024", []):
        lines.append(f"- `{row.get('value')}`: `{format_int(row.get('count'))}`")
    lines.append("")

    lines.append("## Top 30 entity_type Values (2024)")
    lines.append("")
    for row in report.get("top_entity_types_2024", []):
        lines.append(f"- `{row.get('value')}`: `{format_int(row.get('count'))}`")
    lines.append("")

    lines.append("## Top 30 target_type Values (2024)")
    lines.append("")
    for row in report.get("top_target_types_2024", []):
        lines.append(f"- `{row.get('value')}`: `{format_int(row.get('count'))}`")
    lines.append("")

    lines.append("## High-Degree Nodes (2024)")
    lines.append("")
    hd = report.get("high_degree_2024", {})
    lines.append("### entity column")
    lines.append("")
    for row in hd.get("entity", []):
        lines.append(f"- `{row.get('node')}`: `{format_int(row.get('degree'))}`")
    lines.append("")
    lines.append("### target column")
    lines.append("")
    for row in hd.get("target", []):
        lines.append(f"- `{row.get('node')}`: `{format_int(row.get('degree'))}`")
    lines.append("")
    lines.append("### combined (entity + target)")
    lines.append("")
    for row in hd.get("combined", []):
        lines.append(f"- `{row.get('node')}`: `{format_int(row.get('degree'))}`")
    lines.append("")

    lines.append("## Missingness")
    lines.append("")
    for row in report.get("missingness", []):
        if not row.get("present"):
            lines.append(f"- `{row.get('column')}`: column not present")
            continue
        pct = row.get("missing_rate")
        pct_str = "N/A" if pct is None else f"{pct * 100:.2f}%"
        lines.append(
            f"- `{row.get('column')}`: "
            f"`{format_int(row.get('missing_rows'))}` / `{format_int(row.get('total_rows'))}` "
            f"({pct_str})"
        )
    lines.append("")

    lines.append("## 2024 Slice Footprint Estimate")
    lines.append("")
    footprint = report.get("estimated_2024_footprint", {})
    lines.append(f"- Estimated on-disk bytes: `{format_int(footprint.get('estimated_disk_bytes'))}`")
    lines.append(f"- Estimated on-disk GiB: `{footprint.get('estimated_disk_gib', 'N/A')}`")
    lines.append(f"- Estimated in-memory bytes: `{format_int(footprint.get('estimated_memory_bytes'))}`")
    lines.append(f"- Estimated in-memory GiB: `{footprint.get('estimated_memory_gib', 'N/A')}`")
    lines.append(f"- Assumed memory inflation factor: `{footprint.get('memory_inflation_factor')}`")
    lines.append("")
    lines.append("## 2024 Slice Viability (All-Company)")
    lines.append("")
    lines.append(f"- Viability label: `{report.get('viability_2024', {}).get('label', 'unknown')}`")
    lines.append(f"- Reason: {report.get('viability_2024', {}).get('reason', 'N/A')}")
    lines.append("")

    warnings = report.get("warnings", [])
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    snapshot_dir, parquet_files = snapshot_parquet_files(
        args.dataset, args.revision, args.cache_dir
    )

    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA enable_progress_bar=false")
    parquet_glob = str(Path(snapshot_dir) / "**" / "*.parquet").replace("\\", "/")
    relation_ref = f"read_parquet('{parquet_glob}', union_by_name=true, filename=true)"
    conn.execute(f"CREATE VIEW kg AS SELECT * FROM {relation_ref}")

    columns = [row["column_name"] for row in fetch_rows(conn, "DESCRIBE SELECT * FROM kg")]
    mapping = pick_columns(columns)
    warnings: list[str] = []

    total_rows_meta = None
    try:
        total_rows_meta = fetch_one_value(
            conn,
            "SELECT SUM(num_rows) FROM parquet_metadata(?)",
            [parquet_glob],
        )
    except Exception:
        total_rows_meta = None

    total_row_count = int(total_rows_meta) if total_rows_meta is not None else int(
        fetch_one_value(conn, "SELECT COUNT(*) FROM kg")
    )

    year_expr = safe_year_expr()
    row_count_by_year = fetch_rows(
        conn,
        f"""
        SELECT
            {year_expr} AS year,
            COUNT(*) AS row_count
        FROM kg
        GROUP BY 1
        ORDER BY row_count DESC
        """,
    )

    row_count_2024 = int(
        fetch_one_value(conn, f"SELECT COUNT(*) FROM kg WHERE {year_expr} = 2024")
    )

    def unique_values_2024(col: str) -> tuple[int | None, list[str]]:
        if col not in columns:
            warnings.append(f"Column '{col}' not found.")
            return None, []
        cnt = int(
            fetch_one_value(
                conn,
                f"""
                SELECT COUNT(DISTINCT {col})
                FROM kg
                WHERE {year_expr} = 2024
                  AND {col} IS NOT NULL
                """,
            )
        )
        vals = fetch_rows(
            conn,
            f"""
            SELECT DISTINCT CAST({col} AS VARCHAR) AS value
            FROM kg
            WHERE {year_expr} = 2024
              AND {col} IS NOT NULL
            ORDER BY 1
            LIMIT ?
            """,
            [args.unique_list_cap],
        )
        return cnt, [r["value"] for r in vals]

    ticker_count, _ = unique_values_2024("ticker")
    source_file_count, _ = unique_values_2024("source_file")

    required_chunk_cols = ["ticker", "year", "source_file", "page_id", "chunk_id"]
    missing_chunk_cols = [c for c in required_chunk_cols if c not in columns]
    if missing_chunk_cols:
        warnings.append(
            "Missing chunk-key columns; cannot compute exact unique chunk keys: "
            + ", ".join(missing_chunk_cols)
        )
        chunk_key_count = None
    else:
        chunk_key_count = int(
            fetch_one_value(
                conn,
                f"""
                SELECT COUNT(DISTINCT CONCAT_WS(
                    '|',
                    CAST(ticker AS VARCHAR),
                    CAST({year_expr} AS VARCHAR),
                    CAST(source_file AS VARCHAR),
                    CAST(page_id AS VARCHAR),
                    CAST(chunk_id AS VARCHAR)
                ))
                FROM kg
                WHERE {year_expr} = 2024
                """,
            )
        )

    def top_values_2024(col: str | None) -> list[dict[str, Any]]:
        if not col:
            return []
        rows = fetch_rows(
            conn,
            f"""
            SELECT
                CAST({col} AS VARCHAR) AS value,
                COUNT(*) AS count
            FROM kg
            WHERE {year_expr} = 2024
              AND {col} IS NOT NULL
            GROUP BY 1
            ORDER BY count DESC, value ASC
            LIMIT 30
            """,
        )
        return rows

    def sample_values_2024(col: str) -> list[str]:
        if col not in columns:
            return []
        rows = fetch_rows(
            conn,
            f"""
            SELECT CAST({col} AS VARCHAR) AS value
            FROM kg
            WHERE {year_expr} = 2024
              AND {col} IS NOT NULL
            GROUP BY 1
            ORDER BY COUNT(*) DESC, value ASC
            LIMIT 30
            """,
        )
        return [r["value"] for r in rows]

    top_relationships_2024 = top_values_2024(mapping.relationship)
    top_entity_types_2024 = top_values_2024(mapping.entity_type)
    top_target_types_2024 = top_values_2024(mapping.target_type)
    top_tickers_2024 = sample_values_2024("ticker")
    top_source_files_2024 = sample_values_2024("source_file")

    if not mapping.relationship:
        warnings.append("No relationship-like column found.")
    if not mapping.entity_type:
        warnings.append("No entity_type-like column found.")
    if not mapping.target_type:
        warnings.append("No target_type-like column found.")

    high_degree: dict[str, list[dict[str, Any]]] = {"entity": [], "target": [], "combined": []}
    if mapping.entity:
        high_degree["entity"] = fetch_rows(
            conn,
            f"""
            SELECT
                CAST({mapping.entity} AS VARCHAR) AS node,
                COUNT(*) AS degree
            FROM kg
            WHERE {year_expr} = 2024
              AND {mapping.entity} IS NOT NULL
            GROUP BY 1
            ORDER BY degree DESC, node ASC
            LIMIT 30
            """,
        )
    else:
        warnings.append("No entity/source-node column found for high-degree entities.")

    if mapping.target:
        high_degree["target"] = fetch_rows(
            conn,
            f"""
            SELECT
                CAST({mapping.target} AS VARCHAR) AS node,
                COUNT(*) AS degree
            FROM kg
            WHERE {year_expr} = 2024
              AND {mapping.target} IS NOT NULL
            GROUP BY 1
            ORDER BY degree DESC, node ASC
            LIMIT 30
            """,
        )
    else:
        warnings.append("No target/object-node column found for high-degree targets.")

    if mapping.entity and mapping.target:
        high_degree["combined"] = fetch_rows(
            conn,
            f"""
            WITH nodes AS (
                SELECT CAST({mapping.entity} AS VARCHAR) AS node
                FROM kg
                WHERE {year_expr} = 2024
                  AND {mapping.entity} IS NOT NULL
                UNION ALL
                SELECT CAST({mapping.target} AS VARCHAR) AS node
                FROM kg
                WHERE {year_expr} = 2024
                  AND {mapping.target} IS NOT NULL
            )
            SELECT node, COUNT(*) AS degree
            FROM nodes
            GROUP BY 1
            ORDER BY degree DESC, node ASC
            LIMIT 30
            """,
        )

    missingness = [
        missingness_for_column(conn, "kg", "chunk_text"),
        missingness_for_column(conn, "kg", "ticker"),
        missingness_for_column(conn, "kg", "year"),
        missingness_for_column(conn, "kg", "source_file"),
        missingness_for_column(conn, "kg", "page_id"),
        missingness_for_column(conn, "kg", "chunk_id"),
    ]

    total_parquet_bytes = sum(os.path.getsize(p) for p in parquet_files)
    estimated_disk_bytes = None
    estimated_memory_bytes = None
    if total_row_count > 0:
        estimated_disk_bytes = int(total_parquet_bytes * (row_count_2024 / total_row_count))
        # Conservative default: in-memory tabular materialization often expands compressed parquet.
        memory_inflation_factor = 3.0
        estimated_memory_bytes = int(estimated_disk_bytes * memory_inflation_factor)
    else:
        memory_inflation_factor = 3.0

    def to_gib(n: int | None) -> float | None:
        if n is None:
            return None
        return round(n / (1024 ** 3), 4)

    est_mem_gib = to_gib(estimated_memory_bytes)
    if est_mem_gib is None:
        viability = {
            "label": "unknown",
            "reason": "Could not estimate 2024 in-memory footprint from available metadata.",
        }
    elif est_mem_gib <= 8:
        viability = {
            "label": "likely_viable_local",
            "reason": "Estimated 2024 in-memory footprint is <= 8 GiB.",
        }
    elif est_mem_gib <= 24:
        viability = {
            "label": "viable_with_care",
            "reason": "Estimated 2024 in-memory footprint is between 8 and 24 GiB; use lazy scans.",
        }
    else:
        viability = {
            "label": "likely_too_large_to_materialize",
            "reason": "Estimated 2024 in-memory footprint is > 24 GiB; avoid full materialization.",
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "revision": args.revision,
        "snapshot_dir": snapshot_dir,
        "cache_dir_arg": args.cache_dir,
        "num_parquet_files": len(parquet_files),
        "parquet_files_sample": parquet_files[:20],
        "available_columns": columns,
        "column_mapping_used": {
            "relationship": mapping.relationship,
            "entity_type": mapping.entity_type,
            "target_type": mapping.target_type,
            "entity": mapping.entity,
            "target": mapping.target,
        },
        "total_row_count": total_row_count,
        "row_count_by_year": row_count_by_year,
        "row_count_2024": row_count_2024,
        "uniques_2024": {
            "ticker_count": ticker_count,
            "top_tickers_by_freq_sample": top_tickers_2024,
            "source_file_count": source_file_count,
            "top_source_files_by_freq_sample": top_source_files_2024,
            "chunk_key_count": chunk_key_count,
        },
        "top_relationships_2024": top_relationships_2024,
        "top_entity_types_2024": top_entity_types_2024,
        "top_target_types_2024": top_target_types_2024,
        "high_degree_2024": high_degree,
        "missingness": missingness,
        "estimated_2024_footprint": {
            "total_parquet_bytes_all_years": total_parquet_bytes,
            "estimated_disk_bytes": estimated_disk_bytes,
            "estimated_disk_gib": to_gib(estimated_disk_bytes),
            "estimated_memory_bytes": estimated_memory_bytes,
            "estimated_memory_gib": to_gib(estimated_memory_bytes),
            "memory_inflation_factor": memory_inflation_factor,
        },
        "viability_2024": viability,
        "notes": {
            "year_filter": "TRY_CAST(year AS INTEGER) = 2024",
            "unique_list_cap": args.unique_list_cap,
            "method": "DuckDB over parquet files from Hugging Face snapshot_download",
        },
        "warnings": warnings,
    }

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    write_markdown_report(str(out_md), report)

    print(f"Wrote JSON report: {out_json}")
    print(f"Wrote Markdown report: {out_md}")


if __name__ == "__main__":
    main()
