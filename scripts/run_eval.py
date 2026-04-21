import csv
from pathlib import Path

from finance_graph.eval import compute_evidence_overlap_at_k, compute_hit_at_k
from finance_graph.utils import read_jsonl


def score_system(name: str, questions: list[dict]) -> dict:
    outputs = list(read_jsonl(Path(f"artifacts/retrieval/{name}.jsonl")))
    return {
        "system": name,
        "num_questions": len(questions),
        "hit_at_5": round(compute_hit_at_k(questions, outputs, k=5), 4),
        "hit_at_10": round(compute_hit_at_k(questions, outputs, k=10), 4),
        "evidence_overlap_at_5": round(compute_evidence_overlap_at_k(questions, outputs, k=5), 4),
    }


def main() -> None:
    questions = list(read_jsonl(Path("data/eval/questions/frozen_questions.jsonl")))
    rows = [score_system("text", questions), score_system("graph", questions), score_system("hybrid", questions)]
    out_path = Path("artifacts/eval/results_table.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
