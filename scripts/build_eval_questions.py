from pathlib import Path

from finance_graph.utils import read_jsonl, write_jsonl


def main() -> None:
    chunks = list(read_jsonl(Path("data/processed/text_chunks/text_chunks.jsonl")))
    edges = list(read_jsonl(Path("data/processed/graph_edges/graph_edges.jsonl")))
    companies = sorted({c["company"] for c in chunks})
    questions = []
    qid = 1
    for company in companies[:10]:
        company_chunks = [c for c in chunks if c["company"] == company]
        metric_edges = [e for e in edges if e["source"] == company and e["relation"] == "reports_metric"]
        risk_edges = [e for e in edges if e["source"] == company and e["relation"] == "mentions_risk"]
        if not company_chunks or (not metric_edges and not risk_edges):
            continue
        primary_edge = metric_edges[0] if metric_edges else risk_edges[0]
        questions.append(
            {
                "schema_version": "1.0",
                "question_id": f"Q{qid:04d}",
                "question": f"Which company has 2023 10-K evidence for {company} and a reported financial metric?",
                "reasoning_type": "multi_hop_entity",
                "target_entities": [company],
                "expected_answer": company,
                "supporting_evidence": [company_chunks[0]["chunk_id"], primary_edge["edge_id"]],
                "notes": "real_data_slice_metric",
            }
        )
        qid += 1
        if risk_edges:
            questions.append(
                {
                    "schema_version": "1.0",
                    "question_id": f"Q{qid:04d}",
                    "question": f"Which company has 2023 10-K evidence for {company} and a documented risk factor?",
                    "reasoning_type": "multi_hop_entity",
                    "target_entities": [company],
                    "expected_answer": company,
                    "supporting_evidence": [
                        company_chunks[min(1, len(company_chunks) - 1)]["chunk_id"],
                        risk_edges[0]["edge_id"],
                    ],
                    "notes": "real_data_slice_risk",
                }
            )
            qid += 1
    if len(companies) >= 3 and edges:
        questions.append(
            {
                "schema_version": "1.0",
                "question_id": f"Q{qid:04d}",
                "question": "Which companies in this 2023 slice show both metric and risk evidence in 10-K filings?",
                "reasoning_type": "multi_hop_entity",
                "target_entities": companies[:6],
                "expected_answer": ", ".join(companies[:6]),
                "supporting_evidence": [edges[0]["edge_id"], edges[min(1, len(edges) - 1)]["edge_id"]],
                "notes": "cross_entity_slice",
            }
        )
    write_jsonl(Path("data/eval/questions/frozen_questions.jsonl"), questions[:20])


if __name__ == "__main__":
    main()
