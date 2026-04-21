from pathlib import Path

from finance_graph.graph_pipeline import filter_edges_for_graph_traversal, k_hop_paths
from finance_graph.retrievers import graph_retrieve, hybrid_retrieve, text_retrieve
from finance_graph.utils import read_jsonl, write_jsonl


def main() -> None:
    questions = list(read_jsonl(Path("data/eval/questions/frozen_questions.jsonl")))
    chunks = list(read_jsonl(Path("data/processed/text_chunks/text_chunks.jsonl")))
    edges = list(read_jsonl(Path("data/processed/graph_edges/graph_edges.jsonl")))

    text_out = []
    graph_out = []
    hybrid_out = []
    for q in questions:
        filtered_edges = filter_edges_for_graph_traversal(edges, q["question"])
        seed_entities = sorted(
            {e["source"] for e in filtered_edges if e.get("source_type") == "Company"}
        )
        graph_paths = k_hop_paths(filtered_edges, seed_entities, max_hops=2)
        t = text_retrieve(q["question"], chunks, top_k=5)
        g = graph_retrieve(q["question"], graph_paths, top_k=5)
        h = hybrid_retrieve(q["question"], t, g, top_k=5)
        text_out.append({"question_id": q["question_id"], "results": t})
        graph_out.append({"question_id": q["question_id"], "results": g})
        hybrid_out.append({"question_id": q["question_id"], "results": h})

    write_jsonl(Path("artifacts/retrieval/text.jsonl"), text_out)
    write_jsonl(Path("artifacts/retrieval/graph.jsonl"), graph_out)
    write_jsonl(Path("artifacts/retrieval/hybrid.jsonl"), hybrid_out)


if __name__ == "__main__":
    main()
