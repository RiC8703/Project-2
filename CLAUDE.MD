# Project Rules: IE7275 Bluebikes Hourly Demand Forecasting
Master plan: `docs/IE7275_Project2_Execution_Plan.pdf` (follow MUST items first, then SHOULD).

## Shared Data & Evaluation Contract (DO NOT VIOLATE)
- **Random Seed:** `SEED = 42` everywhere.
- **Chronological Splits (Never Shuffle):**
  - Train: `2022-01-01` → `2024-12-31` (fit scalers/normalizers here ONLY)
  - Validation: `2025-01-01` → `2025-12-31` (tuning, early stopping, selection)
  - Test: `2026-01-01` → `2026-09-30` (retrain on Train+Val before final test runs)
- **Rolling Origins:** Every Monday 00:00 in Test (~39 origins) + 13 Mondays in Oct–Dec 2025 ("fall check"). At each origin, predict `h = 1..168`.
- **Forecast Output Schema (`results/forecasts/{model}__{exog|noexog}.parquet`):**
  Every model MUST output exact columns:
  `origin` (datetime), `ds` (datetime), `h` (int 1..168), `y_hat` (float, raw trip counts), `lo80` (float or NaN), `hi80` (float or NaN), `model` (str), `exog` (bool), `fit_seconds` (float).
- **Scale Rules:** Neural & Foundation models train on `log1p(y)` and back-transform with `expm1` before saving. LightGBM and statistical models use raw scale (or validate log vs raw for Prophet/ETS).

## File Ownership & Git Rules
- Never commit raw trip ZIPs, `.parquet` data files, or model checkpoints (keep in `.gitignore`).
- Only edit files assigned to your agent role. Do not modify `src/evaluate.py` once frozen.
