# Cleanup manifest (HAG-18, 2026-12-06)

Moved to the macOS Trash (`~/.Trash`), not deleted, so everything can be restored. Frozen files (`src/evaluate.py`, `data/processed/hourly.parquet`, `results/forecasts/*.parquet`) were not touched.

| path | size | why it is not needed |
|---|---:|---|
| `data/raw/trips` | 949.2 MB | Raw monthly trip ZIPs (57 files); re-downloaded by `python -m src.data` |
| `data/interim` | 319.1 MB | Monthly harmonized trip parquet + hourly_trips.parquet; rebuilt by `python -m src.data` |
| `checkpoints` | 785.7 MB | Venkat's neuralforecast model checkpoints; only reused when retraining (RUN_TRAINING=True retrains from scratch without them) |
| `results/venkat` | 5.9 MB | Venkat's per-seed part files, 1-seed backup, pipeline timing logs; merged results already in results/forecasts and results/timings |
| `logs` | 0.0 MB | Pipeline and pip logs from the Dec 5 run |
| `.playwright-mcp` | 0.0 MB | Leftover browser-tool session logs |
| `src/__pycache__` | 0.2 MB | Python bytecode cache |
| `notebooks/__pycache__` | 0.0 MB | Python bytecode cache |
| `.DS_Store` | 0.0 MB | macOS folder metadata |
| **total in project** | **2.06 GB** | |

Also trashed: Rishi's scratch copies outside the project (extracted trip CSVs, test files), 100 MB.

## Moved (not deleted)

| from | to |
|---|---|
| `IE7275_GroupProject2_Fall2026.pdf` | `docs/IE7275_GroupProject2_Fall2026.pdf` |
| `IE7275_Project2_Execution_Plan.pdf` | `docs/IE7275_Project2_Execution_Plan.pdf` |
| `IE7275_Project2_Proposal_Bluebikes_3pg.tex` | `docs/IE7275_Project2_Proposal_Bluebikes_3pg.tex` |
| `IE7275_Project2_Proposal_Bluebikes_Final.pdf` | `docs/IE7275_Project2_Proposal_Bluebikes_Final.pdf` |
