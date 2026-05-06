# Data cache and 2024 slice

## Raw source

The upstream knowledge graph is the Hugging Face dataset [domyn/FinReflectKG](https://huggingface.co/datasets/domyn/FinReflectKG). Build and inspection scripts use `huggingface_hub.snapshot_download` to reuse the same cached parquet shards locally.

## Where files are cached

By default, Hugging Face stores downloads under the user cache (on Windows often on the system drive, e.g. under `%USERPROFILE%\.cache\huggingface`).

To move the cache to another drive or folder, set either:

- `HF_HOME` — root for HF data and hub cache, or  
- `HUGGINGFACE_HUB_CACHE` — directory used specifically for hub downloads.

Example (PowerShell):

```powershell
$env:HF_HOME = "D:\hf"
python scripts\build_finreflectkg_2024_slice.py
```

## Processed artifacts (gitignored)

Materialized outputs from `scripts/build_finreflectkg_2024_slice.py` live under `data/processed/finreflectkg_2024/` (for example `triples_2024.parquet`, `chunks_2024.parquet`, `edges_2024.parquet`, `nodes_2024.parquet`). That directory is listed in `.gitignore` so generated parquet and reports are not committed.

Inspection and build summaries under `artifacts/reports/` are also gitignored.

## Active experiment corpus

The **main active experiment corpus** is all rows whose **source filing metadata** has **`year == 2024`**. There is **no default company-list subset**; all companies present in the 2024 slice remain in scope.
