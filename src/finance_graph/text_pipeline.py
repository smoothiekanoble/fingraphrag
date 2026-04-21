from typing import Iterable

from finance_graph.utils import stable_id


def chunk_text(
    *,
    text: str,
    company: str,
    ticker: str,
    cik: str,
    filing_type: str,
    filing_year: int,
    section: str,
    source_document: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk_body = text[start:end].strip()
        if chunk_body:
            chunk_id = stable_id("ck", f"{source_document}:{section}:{start}:{end}")
            chunks.append(
                {
                    "schema_version": "1.0",
                    "chunk_id": chunk_id,
                    "company": company,
                    "ticker": ticker,
                    "cik": cik,
                    "filing_type": filing_type,
                    "filing_year": filing_year,
                    "section": section,
                    "text": chunk_body,
                    "source_document": source_document,
                }
            )
        if end == len(text):
            break
        start = max(0, end - chunk_overlap)
    return chunks


def build_chunks_from_filings(filings: Iterable[dict], **kwargs) -> list[dict]:
    out = []
    for filing in filings:
        out.extend(
            chunk_text(
                text=filing["text"],
                company=filing["company"],
                ticker=filing["ticker"],
                cik=filing["cik"],
                filing_type=filing["filing_type"],
                filing_year=filing["filing_year"],
                section=filing.get("section", "unknown"),
                source_document=filing["source_document"],
                **kwargs,
            )
        )
    return out
