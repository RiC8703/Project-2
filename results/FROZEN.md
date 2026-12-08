# Frozen shared artifacts (HAG-9 gate, 2026-12-05T22:18Z)
Do not modify. Changes need sign-off from god and a re-run of all scores.

| file | sha256 |
|---|---|
| src/evaluate.py | f9da2e9c94efa3f6aeba54885e8b4985932af330cc0a906c7166bbe50cfc7c0e |
| data/processed/hourly.parquet | 177c8cc2dd5f874d0d18447c9da778fd3e41edf3997aa7976481a2a3b293127a |

hourly.parquet: 41,616 rows (2022-01-01 00:00 .. 2026-09-30 23:00), 35 columns, no NaN.
Target for scoring: `y` (never imputed). `y_train` = y with is_outage hours replaced by seasonal naive (training only).
