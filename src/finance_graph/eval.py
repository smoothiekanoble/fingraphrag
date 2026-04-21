def compute_hit_at_k(questions: list[dict], outputs: list[dict], k: int = 5) -> float:
    by_q = {row["question_id"]: row for row in outputs}
    hits = 0
    for q in questions:
        row = by_q.get(q["question_id"], {"results": []})
        top = row["results"][:k]
        target = set(q.get("target_entities", []))
        found = False
        for r in top:
            payload = str(r.get("payload", ""))
            if any(t.lower() in payload.lower() for t in target):
                found = True
                break
        hits += 1 if found else 0
    return hits / max(1, len(questions))


def compute_evidence_overlap_at_k(questions: list[dict], outputs: list[dict], k: int = 5) -> float:
    by_q = {row["question_id"]: row for row in outputs}
    scores = []
    for q in questions:
        expected = set(q.get("supporting_evidence", []))
        if not expected:
            continue
        top_ids = set(r.get("item_id") for r in by_q.get(q["question_id"], {"results": []})["results"][:k])
        scores.append(len(expected.intersection(top_ids)) / len(expected))
    return sum(scores) / max(1, len(scores))
