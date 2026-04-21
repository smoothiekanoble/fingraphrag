from collections import Counter


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.split() if t.strip()]


def text_retrieve(question: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    q = Counter(_tokenize(question))
    scored = []
    for chunk in chunks:
        c = Counter(_tokenize(chunk["text"]))
        score = sum(q[t] * c[t] for t in q)
        scored.append(
            {
                "item_id": chunk["chunk_id"],
                "score": float(score),
                "kind": "text_chunk",
                "payload": chunk,
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def graph_retrieve(question: str, graph_paths: list[dict], top_k: int = 5) -> list[dict]:
    q_tokens = set(_tokenize(question))
    scored = []
    for path in graph_paths:
        entity_tokens = set(_tokenize(path["current_entity"]))
        overlap = len(entity_tokens.intersection(q_tokens))
        scored.append(
            {
                "item_id": "|".join(path["edge_path"]),
                "score": float(overlap + (0.5 * path["hops"])),
                "kind": "graph_path",
                "payload": path,
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def hybrid_retrieve(question: str, text_hits: list[dict], graph_hits: list[dict], top_k: int = 5) -> list[dict]:
    merged = []
    for row in text_hits:
        merged.append({**row, "hybrid_score": (0.7 * row["score"])})
    for row in graph_hits:
        merged.append({**row, "hybrid_score": (0.3 * row["score"])})
    merged.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return merged[:top_k]
