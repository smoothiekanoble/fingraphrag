# Real Data Slice Report

## Chosen KG source

- FinReflectKG was not used in this run due to immediate accessibility constraints in this environment.
- Fallback used (single fallback only): SEC-derived relation slice built directly from real SEC 2023 10-K filings for the selected companies.

## SEC retrieval method

- Source: SEC submissions endpoint `https://data.sec.gov/submissions/CIK{cik}.json`
- Selection: first `10-K` filing in year `2023` per target company.
- Filing fetch: SEC archives URL built from accession + primary document.
- Text handling: basic HTML tag stripping and whitespace normalization.

## Identifier and join strategy

- Primary key: `cik`
- Secondary key: `ticker`
- Name: informational only, not used as primary join key
- Text chunk records carry `company`, `ticker`, `cik`.
- Graph edge records include `source_cik` where the source is company-level.

## Mismatches and dropped entities

- Dropped entities are recorded in `artifacts/reports/data_slice_summary.json` under `dropped_entities`.
- If a company has no accessible 2023 10-K in the SEC recent index, it is dropped.

## Alignment quality assessment

- Alignment is clean enough to proceed for baseline comparisons:
  - common identifiers (`cik`, `ticker`) are present in both text and graph artifacts
  - all generated questions reference entities present in chunk and edge artifacts
- Remaining caveat: fallback KG relations are heuristic SEC-derived relations, not external curated KG semantics.
