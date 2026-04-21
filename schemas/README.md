# Schemas

Contracts are versioned with `schema_version = "1.0"`.

- `text_chunk.schema.json`
- `graph_edge.schema.json`
- `eval_question.schema.json`

## Validate

Use `scripts/validate_artifacts.py` to validate JSONL artifacts against schemas.

## Example records

### text chunk

```json
{"schema_version":"1.0","chunk_id":"ck_001","company":"Apple Inc.","ticker":"AAPL","cik":"0000320193","filing_type":"10-K","filing_year":2023,"section":"Risk Factors","text":"Sample text.","source_document":"aapl_10k_2023.txt"}
```

### graph edge

```json
{"schema_version":"1.0","edge_id":"e_001","source":"Apple Inc.","source_type":"Company","relation":"reports_metric","target":"Net sales","target_type":"Metric","provenance":"10-K 2023"}
```

### evaluation question

```json
{"schema_version":"1.0","question_id":"Q0001","question":"Which company reported net sales growth and cited supply chain risk?","reasoning_type":"multi_hop_entity","target_entities":["Apple Inc."],"supporting_evidence":["ck_001","e_001"],"notes":"Toy example"}
```
