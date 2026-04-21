import json
from pathlib import Path

from jsonschema import validate

from finance_graph.utils import read_jsonl


def validate_jsonl(schema_path: Path, data_path: Path) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for row in read_jsonl(data_path):
        validate(instance=row, schema=schema)
    print(f"validated {data_path} against {schema_path}")


def main() -> None:
    validate_jsonl(Path("schemas/text_chunk.schema.json"), Path("data/processed/text_chunks/text_chunks.jsonl"))
    validate_jsonl(Path("schemas/graph_edge.schema.json"), Path("data/processed/graph_edges/graph_edges.jsonl"))
    validate_jsonl(Path("schemas/eval_question.schema.json"), Path("data/eval/questions/frozen_questions.jsonl"))


if __name__ == "__main__":
    main()
