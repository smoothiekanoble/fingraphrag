import json
import re
from pathlib import Path

import requests

from finance_graph.graph_pipeline import k_hop_paths, normalize_edges
from finance_graph.text_pipeline import build_chunks_from_filings
from finance_graph.utils import write_jsonl

SEC_HEADERS = {
    "User-Agent": "CSCE689-GraphLearning-Project (academic-use@example.com)",
    "Accept-Encoding": "gzip, deflate",
}

COMPANIES = [
    {"ticker": "AAPL", "cik": "0000320193", "company": "Apple Inc."},
    {"ticker": "MSFT", "cik": "0000789019", "company": "Microsoft Corporation"},
    {"ticker": "NVDA", "cik": "0001045810", "company": "NVIDIA Corporation"},
    {"ticker": "JPM", "cik": "0000019617", "company": "JPMorgan Chase & Co."},
    {"ticker": "AMZN", "cik": "0001018724", "company": "Amazon.com, Inc."},
    {"ticker": "GOOGL", "cik": "0001652044", "company": "Alphabet Inc."},
    {"ticker": "META", "cik": "0001326801", "company": "Meta Platforms, Inc."},
    {"ticker": "TSLA", "cik": "0001318605", "company": "Tesla, Inc."},
]


def _clean_text(text: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", no_tags).strip()


def _fetch_one_10k_2023(cik: str) -> dict | None:
    sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    response = requests.get(sub_url, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()
    payload = response.json()
    filings = payload.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    dates = filings.get("filingDate", [])
    accessions = filings.get("accessionNumber", [])
    docs = filings.get("primaryDocument", [])
    for form, date, accession, doc in zip(forms, dates, accessions, docs):
        if form == "10-K" and date.startswith("2023-"):
            accession_compact = accession.replace("-", "")
            filing_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_compact}/{doc}"
            filing_resp = requests.get(filing_url, headers=SEC_HEADERS, timeout=60)
            filing_resp.raise_for_status()
            return {
                "filing_date": date,
                "accession": accession,
                "doc_name": doc,
                "source_url": filing_url,
                "text": _clean_text(filing_resp.text),
            }
    return None


def _derive_edges(company: str, ticker: str, cik: str, source_document: str, text: str) -> list[dict]:
    relation_rows = [
        {
            "source": company,
            "source_type": "Company",
            "relation": "has_ticker",
            "target": ticker,
            "target_type": "Ticker",
            "provenance": source_document,
            "source_cik": cik,
        },
        {
            "source": company,
            "source_type": "Company",
            "relation": "has_cik",
            "target": cik,
            "target_type": "CIK",
            "provenance": source_document,
            "source_cik": cik,
        },
    ]
    metric_terms = ["revenue", "net sales", "operating income", "cash flow", "margin", "earnings"]
    risk_terms = ["risk", "regulatory", "supply chain", "cybersecurity", "inflation", "litigation"]
    lowered = text.lower()
    for term in metric_terms:
        if term in lowered:
            relation_rows.append(
                {
                    "source": company,
                    "source_type": "Company",
                    "relation": "reports_metric",
                    "target": term,
                    "target_type": "Metric",
                    "provenance": source_document,
                    "source_cik": cik,
                }
            )
            relation_rows.append(
                {
                    "source": term,
                    "source_type": "Metric",
                    "relation": "metric_category",
                    "target": "financial_performance",
                    "target_type": "Category",
                    "provenance": source_document,
                }
            )
            break
    for term in risk_terms:
        if term in lowered:
            relation_rows.append(
                {
                    "source": company,
                    "source_type": "Company",
                    "relation": "mentions_risk",
                    "target": term,
                    "target_type": "Risk",
                    "provenance": source_document,
                    "source_cik": cik,
                }
            )
            relation_rows.append(
                {
                    "source": term,
                    "source_type": "Risk",
                    "relation": "risk_category",
                    "target": "enterprise_risk",
                    "target_type": "Category",
                    "provenance": source_document,
                }
            )
            break
    return relation_rows


def main() -> None:
    filings = []
    raw_edges = []
    sec_meta_out = []
    dropped = []
    for row in COMPANIES:
        fetched = _fetch_one_10k_2023(row["cik"])
        if not fetched:
            dropped.append({"ticker": row["ticker"], "cik": row["cik"], "reason": "no_2023_10k_found"})
            continue
        source_document = f"{row['ticker'].lower()}_10k_2023_{fetched['accession'].replace('-', '')}.txt"
        filings.append(
            {
                "company": row["company"],
                "ticker": row["ticker"],
                "cik": row["cik"],
                "filing_type": "10-K",
                "filing_year": 2023,
                "section": "filing_full_text",
                "source_document": source_document,
                "text": fetched["text"][:120000],
            }
        )
        sec_meta_out.append(
            {
                "ticker": row["ticker"],
                "cik": row["cik"],
                "company": row["company"],
                "form": "10-K",
                "filing_date": fetched["filing_date"],
                "filing_year": 2023,
                "accession": fetched["accession"],
                "source_document": source_document,
                "source_url": fetched["source_url"],
            }
        )
        raw_edges.extend(
            _derive_edges(
                company=row["company"],
                ticker=row["ticker"],
                cik=row["cik"],
                source_document=source_document,
                text=fetched["text"],
            )
        )

    chunks = build_chunks_from_filings(filings, chunk_size=1000, chunk_overlap=150)
    write_jsonl(Path("data/processed/text_chunks/text_chunks.jsonl"), chunks)
    edges = normalize_edges(raw_edges)
    write_jsonl(Path("data/processed/graph_edges/graph_edges.jsonl"), edges)
    seed_entities = sorted({e["source"] for e in edges if e.get("source_type") == "Company"})
    paths = k_hop_paths(edges, seed_entities, max_hops=2)
    write_jsonl(Path("data/processed/graph_edges/graph_paths.jsonl"), paths)
    write_jsonl(Path("data/raw/sec/metadata/filings_index.jsonl"), sec_meta_out)
    Path("data/raw/kg/README.md").parent.mkdir(parents=True, exist_ok=True)
    Path("data/raw/kg/README.md").write_text(
        "Fallback KG source: SEC-derived relation slice from fetched 2023 10-K filings.\n",
        encoding="utf-8",
    )
    Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
    Path("artifacts/reports/data_slice_summary.json").write_text(
        json.dumps(
            {
                "requested_companies": len(COMPANIES),
                "fetched_filings": len(sec_meta_out),
                "dropped_entities": dropped,
                "graph_edges": len(edges),
                "text_chunks": len(chunks),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
