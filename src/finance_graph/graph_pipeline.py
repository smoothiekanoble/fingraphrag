import re
from collections import defaultdict, deque

from finance_graph.utils import stable_id

_EXCLUDED_CATEGORY_RELATIONS = frozenset({"metric_category", "risk_category"})
_IDENTIFIER_QUERY_PATTERN = re.compile(
    r"\b(cik|ticker|ticker symbol|stock symbol|cusip|isin|exchange listing|sec identifier)\b",
    re.I,
)


def filter_edges_for_graph_traversal(edges: list[dict], question: str) -> list[dict]:
    """Edge list for k-hop path construction only; graph edge records on disk unchanged."""
    q = question or ""
    allow_identifier_edges = bool(_IDENTIFIER_QUERY_PATTERN.search(q))
    out: list[dict] = []
    for edge in edges:
        rel = edge.get("relation", "")
        if rel in _EXCLUDED_CATEGORY_RELATIONS:
            continue
        if rel in ("has_cik", "has_ticker") and not allow_identifier_edges:
            continue
        out.append(edge)
    return out


def normalize_edges(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        payload = f'{row["source"]}|{row["relation"]}|{row["target"]}|{row.get("provenance","")}'
        out.append(
            {
                "schema_version": "1.0",
                "edge_id": stable_id("e", payload),
                "source": row["source"],
                "source_type": row.get("source_type", "Entity"),
                "relation": row["relation"],
                "target": row["target"],
                "target_type": row.get("target_type", "Entity"),
                "provenance": row.get("provenance", ""),
                "source_cik": row.get("source_cik", ""),
                "target_cik": row.get("target_cik", ""),
            }
        )
    return out


def build_adjacency(edges: list[dict]) -> dict[str, list[dict]]:
    graph = defaultdict(list)
    for edge in edges:
        graph[edge["source"]].append(edge)
    return graph


def k_hop_paths(edges: list[dict], seed_entities: list[str], max_hops: int = 2) -> list[dict]:
    graph = build_adjacency(edges)
    results = []
    for seed in seed_entities:
        queue = deque([(seed, [], 0)])
        while queue:
            node, path, hops = queue.popleft()
            if hops == max_hops:
                continue
            for edge in graph.get(node, []):
                new_path = path + [edge["edge_id"]]
                results.append(
                    {
                        "seed_entity": seed,
                        "current_entity": edge["target"],
                        "hops": hops + 1,
                        "edge_path": new_path,
                    }
                )
                queue.append((edge["target"], new_path, hops + 1))
    return results
