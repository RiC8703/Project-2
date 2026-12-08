# Evaluation summary

Models: 31 runs (ARIMA_SDiff168 (noexog), ARIMA_SDiff168 (exog), ChronosBolt (noexog), ChronosBoltFT (noexog), GRU (noexog), GRU (exog), LSTM (noexog), LSTM (exog), LightGBM (noexog), LightGBM (exog), LightGBM_eventsonly (exog), LightGBM_fcstweather (exog), LightGBM_redsox (exog), LightGBM_weatheronly (exog), MSTL_AutoETS (noexog), Moirai (noexog), Moirai (exog), NHITS (noexog), NHITS (exog), Naive (noexog), PatchTST (noexog), Prophet (noexog), Prophet (exog), SeasonalNaive168 (noexog), SeasonalNaive24 (noexog), TCN (noexog), TCN (exog), TimesFM (noexog), WindowAverage4w (noexog), XGBoost (noexog), XGBoost (exog)).
MAE/RMSE in trips per hour, sMAPE in %, MASE relative to the 168 h seasonal naive (train in-sample).
Mean ± std over origins; **bold** = best in column. h=1 is always Monday 00:00 (a low-volume hour).

## 1. Benchmark, test (39 origins, Jan-Sep 2026)

| model | h=1 MAE | h=1 RMSE | h=1 sMAPE | h=1 MASE | h=1-24 MAE | h=1-24 RMSE | h=1-24 sMAPE | h=1-24 MASE | h=1-168 MAE | h=1-168 RMSE | h=1-168 sMAPE | h=1-168 MASE | n origins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (exog) | 16.68 ± 19.47 | 16.68 ± 19.47 | 26.13 ± 41.67 | 0.13 ± 0.16 | **72.45 ± 37.01** | **103.56 ± 54.62** | 27.77 ± 37.19 | **0.58 ± 0.30** | **69.26 ± 24.02** | **109.09 ± 38.07** | 19.86 ± 12.40 | **0.55 ± 0.19** | 39 |
| LightGBM_redsox (exog) | 17.59 ± 20.33 | 17.59 ± 20.33 | **21.58 ± 31.28** | 0.14 ± 0.16 | 73.25 ± 38.55 | 104.86 ± 56.98 | **27.45 ± 36.01** | 0.58 ± 0.31 | 69.91 ± 23.56 | 110.14 ± 37.10 | **19.76 ± 12.78** | 0.56 ± 0.19 | 39 |
| LightGBM_weatheronly (exog) | 19.05 ± 21.45 | 19.05 ± 21.45 | 25.53 ± 33.44 | 0.15 ± 0.17 | 86.13 ± 47.17 | 124.60 ± 67.60 | 30.71 ± 37.59 | 0.69 ± 0.38 | 72.43 ± 23.87 | 114.76 ± 38.82 | 20.43 ± 12.75 | 0.58 ± 0.19 | 39 |
| XGBoost (exog) | 19.85 ± 21.55 | 19.85 ± 21.55 | 27.30 ± 35.39 | 0.16 ± 0.17 | 78.61 ± 44.26 | 113.25 ± 64.21 | 28.51 ± 37.79 | 0.63 ± 0.35 | 73.65 ± 25.29 | 115.81 ± 38.48 | 20.86 ± 13.89 | 0.59 ± 0.20 | 39 |
| LightGBM_fcstweather (exog) | 17.36 ± 19.28 | 17.36 ± 19.28 | 26.75 ± 41.08 | 0.14 ± 0.15 | 82.20 ± 49.52 | 123.53 ± 88.54 | 28.16 ± 36.82 | 0.66 ± 0.39 | 93.82 ± 36.31 | 158.19 ± 64.97 | 24.02 ± 12.05 | 0.75 ± 0.29 | 39 |
| GRU (exog) | 27.88 ± 28.00 | 27.88 ± 28.00 | 33.22 ± 33.80 | 0.22 ± 0.22 | 101.73 ± 54.36 | 146.55 ± 81.83 | 33.97 ± 36.98 | 0.81 ± 0.43 | 99.67 ± 32.77 | 157.44 ± 55.67 | 26.33 ± 14.12 | 0.79 ± 0.26 | 39 |
| TCN (exog) | 22.61 ± 22.80 | 22.61 ± 22.80 | 29.20 ± 34.39 | 0.18 ± 0.18 | 100.07 ± 45.32 | 149.25 ± 64.14 | 32.32 ± 35.60 | 0.80 ± 0.36 | 99.87 ± 30.97 | 154.20 ± 46.79 | 25.93 ± 14.66 | 0.80 ± 0.25 | 39 |
| NHITS (exog) | 18.16 ± 15.22 | 18.16 ± 15.22 | 25.98 ± 31.08 | 0.14 ± 0.12 | 92.16 ± 49.55 | 130.33 ± 71.22 | 29.92 ± 36.18 | 0.74 ± 0.40 | 101.05 ± 43.22 | 154.51 ± 60.98 | 24.78 ± 13.87 | 0.81 ± 0.34 | 39 |
| LSTM (exog) | 29.22 ± 34.69 | 29.22 ± 34.69 | 35.23 ± 35.39 | 0.23 ± 0.28 | 106.51 ± 50.17 | 155.13 ± 71.46 | 35.44 ± 36.82 | 0.85 ± 0.40 | 106.65 ± 31.74 | 165.44 ± 53.13 | 28.04 ± 14.12 | 0.85 ± 0.25 | 39 |
| ChronosBoltFT (noexog) | 16.61 ± 24.43 | 16.61 ± 24.43 | 22.54 ± 32.87 | 0.13 ± 0.19 | 109.83 ± 77.17 | 157.29 ± 113.61 | 33.60 ± 37.08 | 0.88 ± 0.62 | 111.42 ± 42.35 | 178.79 ± 73.72 | 28.05 ± 12.85 | 0.89 ± 0.34 | 39 |
| LightGBM (noexog) | 22.82 ± 22.43 | 22.82 ± 22.43 | 30.44 ± 34.86 | 0.18 ± 0.18 | 123.24 ± 80.06 | 174.57 ± 118.27 | 37.69 ± 38.25 | 0.98 ± 0.64 | 112.74 ± 39.45 | 184.29 ± 73.06 | 29.70 ± 16.21 | 0.90 ± 0.31 | 39 |
| NHITS (noexog) | 23.09 ± 20.59 | 23.09 ± 20.59 | 30.26 ± 37.01 | 0.18 ± 0.16 | 115.94 ± 72.23 | 167.80 ± 102.00 | 32.16 ± 38.65 | 0.92 ± 0.58 | 113.60 ± 46.07 | 183.80 ± 76.54 | 27.69 ± 17.57 | 0.91 ± 0.37 | 39 |
| TCN (noexog) | 26.59 ± 24.18 | 26.59 ± 24.18 | 38.32 ± 40.10 | 0.21 ± 0.19 | 121.94 ± 107.30 | 171.56 ± 148.90 | 35.01 ± 41.82 | 0.97 ± 0.86 | 114.09 ± 49.49 | 187.62 ± 87.70 | 28.08 ± 18.83 | 0.91 ± 0.39 | 39 |
| LightGBM_eventsonly (exog) | **15.59 ± 16.25** | **15.59 ± 16.25** | 22.78 ± 32.49 | **0.12 ± 0.13** | 115.16 ± 90.35 | 161.72 ± 129.39 | 32.50 ± 39.30 | 0.92 ± 0.72 | 114.61 ± 43.81 | 181.15 ± 71.15 | 27.77 ± 17.10 | 0.91 ± 0.35 | 39 |
| TimesFM (noexog) | 19.20 ± 21.40 | 19.20 ± 21.40 | 26.95 ± 42.35 | 0.15 ± 0.17 | 112.12 ± 84.51 | 158.48 ± 122.50 | 40.26 ± 37.80 | 0.89 ± 0.67 | 115.14 ± 45.01 | 183.83 ± 76.85 | 31.14 ± 15.05 | 0.92 ± 0.36 | 39 |
| GRU (noexog) | 28.59 ± 27.00 | 28.59 ± 27.00 | 41.21 ± 39.77 | 0.23 ± 0.22 | 133.84 ± 98.96 | 187.94 ± 138.85 | 38.37 ± 39.76 | 1.07 ± 0.79 | 119.01 ± 47.72 | 192.68 ± 85.32 | 29.60 ± 17.24 | 0.95 ± 0.38 | 39 |
| ChronosBolt (noexog) | 22.93 ± 25.78 | 22.93 ± 25.78 | 31.96 ± 41.14 | 0.18 ± 0.21 | 110.14 ± 76.77 | 157.62 ± 108.94 | 33.50 ± 38.40 | 0.88 ± 0.61 | 119.44 ± 48.80 | 184.87 ± 76.22 | 29.59 ± 13.25 | 0.95 ± 0.39 | 39 |
| LSTM (noexog) | 26.74 ± 26.94 | 26.74 ± 26.94 | 39.61 ± 42.13 | 0.21 ± 0.21 | 132.35 ± 103.94 | 186.39 ± 145.65 | 38.76 ± 40.35 | 1.06 ± 0.83 | 120.75 ± 53.77 | 194.03 ± 91.34 | 30.66 ± 17.81 | 0.96 ± 0.43 | 39 |
| PatchTST (noexog) | 20.51 ± 20.50 | 20.51 ± 20.50 | 24.24 ± 30.74 | 0.16 ± 0.16 | 127.61 ± 65.68 | 189.78 ± 98.55 | 35.39 ± 35.07 | 1.02 ± 0.52 | 121.22 ± 45.14 | 192.69 ± 71.54 | 28.37 ± 14.48 | 0.97 ± 0.36 | 39 |
| XGBoost (noexog) | 19.74 ± 24.75 | 19.74 ± 24.75 | 26.70 ± 33.84 | 0.16 ± 0.20 | 131.44 ± 84.09 | 185.94 ± 121.64 | 36.14 ± 38.59 | 1.05 ± 0.67 | 122.62 ± 46.76 | 189.68 ± 71.55 | 29.29 ± 16.76 | 0.98 ± 0.37 | 39 |
| ARIMA_SDiff168 (exog) | 28.45 ± 27.21 | 28.45 ± 27.21 | 34.15 ± 40.16 | 0.23 ± 0.22 | 127.06 ± 98.36 | 181.07 ± 144.44 | 38.64 ± 36.31 | 1.01 ± 0.78 | 122.79 ± 45.20 | 195.71 ± 74.56 | 29.86 ± 12.47 | 0.98 ± 0.36 | 39 |
| Moirai (exog) | 18.86 ± 22.08 | 18.86 ± 22.08 | 25.20 ± 33.20 | 0.15 ± 0.18 | 133.09 ± 70.61 | 195.15 ± 103.15 | 38.67 ± 37.82 | 1.06 ± 0.56 | 126.17 ± 43.49 | 196.52 ± 71.56 | 31.46 ± 15.31 | 1.01 ± 0.35 | 39 |
| Moirai (noexog) | 16.69 ± 20.78 | 16.69 ± 20.78 | 22.09 ± 32.13 | 0.13 ± 0.17 | 123.77 ± 72.84 | 180.70 ± 101.63 | 36.03 ± 38.86 | 0.99 ± 0.58 | 126.92 ± 47.88 | 199.88 ± 75.40 | 30.58 ± 14.72 | 1.01 ± 0.38 | 39 |
| WindowAverage4w (noexog) | 30.29 ± 31.59 | 30.29 ± 31.59 | 40.91 ± 39.46 | 0.24 ± 0.25 | 138.33 ± 103.53 | 193.74 ± 138.31 | 38.68 ± 39.43 | 1.10 ± 0.83 | 128.15 ± 45.26 | 201.98 ± 80.66 | 30.66 ± 14.53 | 1.02 ± 0.36 | 39 |
| Prophet (exog) | 42.69 ± 26.25 | 42.69 ± 26.25 | 43.48 ± 33.31 | 0.34 ± 0.21 | 126.15 ± 52.25 | 174.95 ± 69.79 | 37.49 ± 31.59 | 1.01 ± 0.42 | 132.25 ± 41.70 | 194.34 ± 60.56 | 32.73 ± 10.57 | 1.05 ± 0.33 | 39 |
| MSTL_AutoETS (noexog) | 37.52 ± 31.16 | 37.52 ± 31.16 | 64.09 ± 67.13 | 0.30 ± 0.25 | 127.55 ± 71.53 | 174.83 ± 105.19 | 52.87 ± 37.58 | 1.02 ± 0.57 | 134.04 ± 54.43 | 195.38 ± 76.32 | 47.99 ± 21.77 | 1.07 ± 0.43 | 39 |
| ARIMA_SDiff168 (noexog) | 30.40 ± 43.95 | 30.40 ± 43.95 | 44.82 ± 57.94 | 0.24 ± 0.35 | 167.65 ± 112.85 | 234.94 ± 162.08 | 51.69 ± 41.15 | 1.34 ± 0.90 | 146.26 ± 52.73 | 241.08 ± 91.81 | 36.56 ± 17.19 | 1.17 ± 0.42 | 39 |
| SeasonalNaive168 (noexog) | 35.38 ± 32.90 | 35.38 ± 32.90 | 52.51 ± 49.10 | 0.28 ± 0.26 | 171.09 ± 114.02 | 240.08 ± 162.19 | 51.43 ± 49.98 | 1.36 ± 0.91 | 147.08 ± 51.53 | 242.78 ± 90.31 | 36.67 ± 18.47 | 1.17 ± 0.41 | 39 |
| Prophet (noexog) | 32.07 ± 29.22 | 32.07 ± 29.22 | 40.30 ± 44.01 | 0.26 ± 0.23 | 155.33 ± 71.11 | 226.27 ± 98.74 | 41.11 ± 36.69 | 1.24 ± 0.57 | 148.68 ± 45.57 | 229.88 ± 72.43 | 34.89 ± 14.51 | 1.19 ± 0.36 | 39 |
| SeasonalNaive24 (noexog) | 154.33 ± 121.99 | 154.33 ± 121.99 | 85.19 ± 40.91 | 1.23 ± 0.97 | 255.64 ± 124.42 | 348.12 ± 163.13 | 67.76 ± 27.00 | 2.04 ± 0.99 | 258.63 ± 119.81 | 373.51 ± 160.73 | 62.20 ± 18.80 | 2.06 ± 0.96 | 39 |
| Naive (noexog) | 79.31 ± 61.20 | 79.31 ± 61.20 | 59.14 ± 29.45 | 0.63 ± 0.49 | 404.83 ± 197.15 | 528.82 ± 255.01 | 108.89 ± 19.67 | 3.23 ± 1.57 | 428.41 ± 168.64 | 567.63 ± 215.54 | 107.96 ± 12.80 | 3.42 ± 1.35 | 39 |

## 1b. Benchmark, fall check (13 origins, Oct-Dec 2025)

| model | h=1 MAE | h=1 RMSE | h=1 sMAPE | h=1 MASE | h=1-24 MAE | h=1-24 RMSE | h=1-24 sMAPE | h=1-24 MASE | h=1-168 MAE | h=1-168 RMSE | h=1-168 sMAPE | h=1-168 MASE | n origins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (exog) | 12.59 ± 12.11 | 12.59 ± 12.11 | 19.16 ± 18.29 | 0.10 ± 0.10 | **63.64 ± 28.97** | **88.77 ± 43.14** | **24.70 ± 16.53** | **0.51 ± 0.23** | **62.47 ± 25.17** | **92.85 ± 36.88** | **21.92 ± 7.75** | **0.50 ± 0.20** | 13 |
| XGBoost (exog) | 10.69 ± 14.23 | 10.69 ± 14.23 | 15.70 ± 13.53 | 0.09 ± 0.11 | 68.36 ± 50.05 | 93.49 ± 68.20 | 27.04 ± 20.36 | 0.55 ± 0.40 | 66.37 ± 25.18 | 98.48 ± 38.88 | 25.27 ± 9.11 | 0.53 ± 0.20 | 13 |
| LightGBM_redsox (exog) | 15.06 ± 17.49 | 15.06 ± 17.49 | 22.11 ± 23.27 | 0.12 ± 0.14 | 69.82 ± 41.99 | 96.14 ± 56.17 | 26.49 ± 20.11 | 0.56 ± 0.33 | 71.19 ± 28.70 | 104.46 ± 39.44 | 24.97 ± 8.70 | 0.57 ± 0.23 | 13 |
| LightGBM_fcstweather (exog) | 12.42 ± 12.43 | 12.42 ± 12.43 | 18.50 ± 16.88 | 0.10 ± 0.10 | 71.53 ± 29.27 | 102.34 ± 47.53 | 25.83 ± 15.69 | 0.57 ± 0.23 | 73.45 ± 26.24 | 115.44 ± 46.35 | 24.26 ± 7.62 | 0.59 ± 0.21 | 13 |
| LightGBM_weatheronly (exog) | 10.35 ± 15.36 | 10.35 ± 15.36 | 15.35 ± 17.89 | 0.08 ± 0.12 | 78.05 ± 52.49 | 109.78 ± 67.21 | 28.46 ± 22.61 | 0.62 ± 0.42 | 76.38 ± 35.35 | 112.85 ± 49.26 | 26.81 ± 10.47 | 0.61 ± 0.28 | 13 |
| GRU (exog) | 32.25 ± 26.59 | 32.25 ± 26.59 | 38.17 ± 22.13 | 0.26 ± 0.21 | 90.54 ± 56.68 | 123.32 ± 73.63 | 30.79 ± 23.78 | 0.72 ± 0.45 | 78.71 ± 30.83 | 120.58 ± 48.47 | 26.96 ± 14.87 | 0.63 ± 0.25 | 13 |
| LSTM (exog) | 34.79 ± 33.03 | 34.79 ± 33.03 | 42.46 ± 31.62 | 0.28 ± 0.26 | 94.70 ± 64.27 | 125.12 ± 77.87 | 32.35 ± 24.64 | 0.76 ± 0.51 | 79.83 ± 33.10 | 123.17 ± 51.06 | 27.38 ± 13.39 | 0.64 ± 0.26 | 13 |
| TCN (exog) | 26.59 ± 22.64 | 26.59 ± 22.64 | 34.97 ± 21.40 | 0.21 ± 0.18 | 92.07 ± 56.71 | 125.97 ± 75.80 | 29.23 ± 22.63 | 0.73 ± 0.45 | 81.31 ± 38.22 | 124.50 ± 53.41 | 25.59 ± 12.54 | 0.65 ± 0.30 | 13 |
| NHITS (exog) | 18.38 ± 21.15 | 18.38 ± 21.15 | 26.44 ± 28.52 | 0.15 ± 0.17 | 79.76 ± 56.83 | 115.21 ± 79.54 | 25.11 ± 21.17 | 0.64 ± 0.45 | 83.86 ± 28.62 | 128.57 ± 45.11 | 26.59 ± 13.91 | 0.67 ± 0.23 | 13 |
| LightGBM_eventsonly (exog) | 13.04 ± 15.26 | 13.04 ± 15.26 | 19.84 ± 23.13 | 0.10 ± 0.12 | 118.01 ± 123.86 | 160.52 ± 154.96 | 32.51 ± 31.64 | 0.94 ± 0.99 | 93.38 ± 36.61 | 152.12 ± 70.41 | 28.63 ± 13.58 | 0.74 ± 0.29 | 13 |
| LightGBM (noexog) | 18.89 ± 15.51 | 18.89 ± 15.51 | 25.02 ± 20.89 | 0.15 ± 0.12 | 128.11 ± 152.81 | 173.66 ± 196.09 | 33.12 ± 33.03 | 1.02 ± 1.22 | 99.26 ± 43.32 | 165.57 ± 83.52 | 30.22 ± 14.99 | 0.79 ± 0.35 | 13 |
| ARIMA_SDiff168 (exog) | 16.15 ± 14.10 | 16.15 ± 14.10 | 21.89 ± 18.48 | 0.13 ± 0.11 | 116.74 ± 108.85 | 165.11 ± 153.39 | 34.51 ± 28.16 | 0.93 ± 0.87 | 99.63 ± 45.24 | 161.18 ± 78.46 | 30.20 ± 10.69 | 0.79 ± 0.36 | 13 |
| ChronosBoltFT (noexog) | 21.23 ± 16.67 | 21.23 ± 16.67 | 30.52 ± 17.73 | 0.17 ± 0.13 | 114.86 ± 141.11 | 156.97 ± 186.71 | 35.61 ± 33.06 | 0.92 ± 1.13 | 105.16 ± 41.14 | 170.17 ± 75.98 | 35.00 ± 12.36 | 0.84 ± 0.33 | 13 |
| LSTM (noexog) | 28.70 ± 33.38 | 28.70 ± 33.38 | 35.93 ± 31.26 | 0.23 ± 0.27 | 115.36 ± 156.43 | 155.38 ± 202.06 | 31.36 ± 32.07 | 0.92 ± 1.25 | 106.28 ± 41.89 | 175.84 ± 80.72 | 31.95 ± 17.12 | 0.85 ± 0.33 | 13 |
| XGBoost (noexog) | 12.92 ± 13.04 | 12.92 ± 13.04 | 19.12 ± 21.18 | 0.10 ± 0.10 | 129.87 ± 149.49 | 175.42 ± 191.43 | 33.92 ± 32.17 | 1.04 ± 1.19 | 109.06 ± 36.72 | 174.95 ± 70.61 | 34.38 ± 19.78 | 0.87 ± 0.29 | 13 |
| PatchTST (noexog) | **10.02 ± 9.22** | **10.02 ± 9.22** | **14.93 ± 13.04** | **0.08 ± 0.07** | 114.94 ± 107.71 | 165.72 ± 137.07 | 29.81 ± 26.61 | 0.92 ± 0.86 | 110.25 ± 48.77 | 177.66 ± 77.68 | 32.06 ± 19.78 | 0.88 ± 0.39 | 13 |
| TCN (noexog) | 25.75 ± 26.66 | 25.75 ± 26.66 | 33.61 ± 27.35 | 0.21 ± 0.21 | 144.13 ± 141.20 | 194.14 ± 178.05 | 35.95 ± 29.37 | 1.15 ± 1.13 | 112.64 ± 43.71 | 181.92 ± 74.27 | 33.61 ± 12.46 | 0.90 ± 0.35 | 13 |
| NHITS (noexog) | 21.79 ± 20.75 | 21.79 ± 20.75 | 30.01 ± 31.53 | 0.17 ± 0.17 | 107.07 ± 114.94 | 148.49 ± 149.07 | 29.39 ± 29.37 | 0.85 ± 0.92 | 113.41 ± 34.42 | 185.05 ± 58.37 | 32.20 ± 13.71 | 0.90 ± 0.27 | 13 |
| Prophet (exog) | 18.17 ± 11.80 | 18.17 ± 11.80 | 24.50 ± 16.27 | 0.14 ± 0.09 | 127.78 ± 44.63 | 194.33 ± 70.80 | 39.63 ± 15.28 | 1.02 ± 0.36 | 117.89 ± 45.72 | 187.31 ± 70.64 | 33.60 ± 4.97 | 0.94 ± 0.36 | 13 |
| GRU (noexog) | 32.35 ± 29.82 | 32.35 ± 29.82 | 48.86 ± 37.13 | 0.26 ± 0.24 | 133.87 ± 127.16 | 178.48 ± 161.40 | 37.93 ± 28.74 | 1.07 ± 1.01 | 118.36 ± 43.04 | 188.47 ± 72.51 | 34.87 ± 12.30 | 0.94 ± 0.34 | 13 |
| TimesFM (noexog) | 15.69 ± 12.48 | 15.69 ± 12.48 | 22.52 ± 25.50 | 0.13 ± 0.10 | 132.77 ± 163.57 | 181.72 ± 213.84 | 42.26 ± 36.01 | 1.06 ± 1.30 | 123.31 ± 51.43 | 197.75 ± 87.54 | 40.46 ± 20.75 | 0.98 ± 0.41 | 13 |
| Moirai (noexog) | 12.72 ± 14.04 | 12.72 ± 14.04 | 15.77 ± 14.59 | 0.10 ± 0.11 | 131.34 ± 127.12 | 185.16 ± 166.36 | 31.66 ± 27.12 | 1.05 ± 1.01 | 124.06 ± 52.84 | 193.38 ± 81.63 | 33.90 ± 19.54 | 0.99 ± 0.42 | 13 |
| ChronosBolt (noexog) | 23.63 ± 20.71 | 23.63 ± 20.71 | 32.30 ± 20.92 | 0.19 ± 0.17 | 138.99 ± 154.08 | 192.00 ± 201.56 | 35.08 ± 30.00 | 1.11 ± 1.23 | 125.36 ± 56.35 | 200.76 ± 90.45 | 36.12 ± 21.52 | 1.00 ± 0.45 | 13 |
| MSTL_AutoETS (noexog) | 28.80 ± 21.67 | 28.80 ± 21.67 | 58.73 ± 72.23 | 0.23 ± 0.17 | 123.97 ± 113.03 | 169.92 ± 160.39 | 50.84 ± 31.85 | 0.99 ± 0.90 | 139.01 ± 66.80 | 203.43 ± 90.48 | 54.08 ± 24.00 | 1.11 ± 0.53 | 13 |
| ARIMA_SDiff168 (noexog) | 14.32 ± 11.65 | 14.32 ± 11.65 | 43.51 ± 70.35 | 0.11 ± 0.09 | 167.07 ± 189.22 | 229.60 ± 250.36 | 51.70 ± 42.69 | 1.33 ± 1.51 | 143.41 ± 64.98 | 233.41 ± 116.07 | 40.21 ± 18.11 | 1.14 ± 0.52 | 13 |
| SeasonalNaive168 (noexog) | 38.92 ± 40.70 | 38.92 ± 40.70 | 47.75 ± 43.39 | 0.31 ± 0.32 | 169.38 ± 194.07 | 231.28 ± 253.41 | 43.79 ± 39.01 | 1.35 ± 1.55 | 143.75 ± 65.49 | 233.81 ± 116.68 | 39.10 ± 17.86 | 1.15 ± 0.52 | 13 |
| Prophet (noexog) | 23.15 ± 24.05 | 23.15 ± 24.05 | 30.81 ± 30.56 | 0.18 ± 0.19 | 165.08 ± 103.51 | 236.89 ± 133.34 | 45.78 ± 24.21 | 1.32 ± 0.83 | 145.15 ± 56.28 | 219.71 ± 84.65 | 39.84 ± 7.41 | 1.16 ± 0.45 | 13 |
| WindowAverage4w (noexog) | 32.87 ± 27.09 | 32.87 ± 27.09 | 44.10 ± 40.61 | 0.26 ± 0.22 | 153.88 ± 177.92 | 205.82 ± 225.87 | 40.75 ± 38.33 | 1.23 ± 1.42 | 149.05 ± 53.09 | 230.71 ± 91.44 | 39.92 ± 24.80 | 1.19 ± 0.42 | 13 |
| Moirai (exog) | 15.04 ± 16.12 | 15.04 ± 16.12 | 18.05 ± 17.54 | 0.12 ± 0.13 | 138.78 ± 148.10 | 187.13 ± 187.52 | 37.68 ± 33.45 | 1.11 ± 1.18 | 159.57 ± 48.05 | 235.92 ± 70.75 | 44.82 ± 23.77 | 1.27 ± 0.38 | 13 |
| SeasonalNaive24 (noexog) | 172.69 ± 136.97 | 172.69 ± 136.97 | 90.10 ± 44.02 | 1.38 ± 1.09 | 232.10 ± 115.38 | 319.00 ± 160.56 | 65.21 ± 14.15 | 1.85 ± 0.92 | 216.97 ± 102.33 | 305.76 ± 141.79 | 60.15 ± 12.47 | 1.73 ± 0.82 | 13 |
| Naive (noexog) | 51.92 ± 30.07 | 51.92 ± 30.07 | 51.58 ± 17.89 | 0.41 ± 0.24 | 316.44 ± 173.93 | 411.71 ± 226.83 | 103.69 ± 13.02 | 2.52 ± 1.39 | 348.81 ± 169.03 | 466.85 ± 224.36 | 105.19 ± 11.79 | 2.78 ± 1.35 | 13 |

## 2. Ablation (RQ1): exog vs noexog, test MAE

| model | MAE noexog / h=1 | MAE exog / h=1 | % improvement / h=1 | MAE noexog / h=1-24 | MAE exog / h=1-24 | % improvement / h=1-24 | MAE noexog / h=1-168 | MAE exog / h=1-168 | % improvement / h=1-168 |
|---|---|---|---|---|---|---|---|---|---|
| ARIMA_SDiff168 | 30.40 | 28.45 | 6.43 | 167.65 | 127.06 | 24.21 | 146.26 | 122.79 | 16.05 |
| GRU | 28.59 | 27.88 | 2.50 | 133.84 | 101.73 | 24.00 | 119.01 | 99.67 | 16.25 |
| LSTM | 26.74 | 29.22 | -9.29 | 132.35 | 106.51 | 19.52 | 120.75 | 106.65 | 11.68 |
| LightGBM | 22.82 | 16.68 | 26.92 | 123.24 | 72.45 | 41.22 | 112.74 | 69.26 | 38.57 |
| Moirai | 16.69 | 18.86 | -12.99 | 123.77 | 133.09 | -7.53 | 126.92 | 126.17 | 0.59 |
| NHITS | 23.09 | 18.16 | 21.38 | 115.94 | 92.16 | 20.51 | 113.60 | 101.05 | 11.05 |
| Prophet | 32.07 | 42.69 | -33.12 | 155.33 | 126.15 | 18.79 | 148.68 | 132.25 | 11.05 |
| TCN | 26.59 | 22.61 | 14.97 | 121.94 | 100.07 | 17.94 | 114.09 | 99.87 | 12.46 |
| XGBoost | 19.74 | 19.85 | -0.54 | 131.44 | 78.61 | 40.19 | 122.62 | 73.65 | 39.94 |

## 3-5. Figures

eval_horizon_curve.png, eval_origin_boxplot.png, eval_season_heatmap.png, eval_overlay_*.png in results/figures/


## 6. 80% interval coverage and width (test)

| model | coverage80 / h=1 | mean width / h=1 | coverage80 / h=1-24 | mean width / h=1-24 | coverage80 / h=1-168 | mean width / h=1-168 |
|---|---|---|---|---|---|---|
| ARIMA_SDiff168 (exog) | 0.67 | 72.76 | 0.75 | 601.13 | 0.84 | 622.82 |
| ARIMA_SDiff168 (noexog) | 0.95 | 243.16 | 0.83 | 516.12 | 0.87 | 541.04 |
| ChronosBolt (noexog) | 0.87 | 74.28 | 0.78 | 311.71 | 0.68 | 272.53 |
| ChronosBoltFT (noexog) | 0.87 | 65.11 | 0.77 | 291.26 | 0.73 | 279.29 |
| GRU (exog) | 0.79 | 100.48 | 0.75 | 304.01 | 0.73 | 278.01 |
| GRU (noexog) | 0.74 | 85.90 | 0.67 | 324.37 | 0.67 | 293.56 |
| LSTM (exog) | 0.79 | 92.87 | 0.71 | 296.63 | 0.70 | 276.33 |
| LSTM (noexog) | 0.67 | 90.97 | 0.68 | 324.23 | 0.67 | 296.24 |
| LightGBM (exog) | 1.00 | 179.67 | 0.76 | 191.35 | 0.77 | 185.51 |
| LightGBM (noexog) | 1.00 | 292.19 | 0.78 | 324.87 | 0.79 | 303.18 |
| LightGBM_eventsonly (exog) | 1.00 | 238.92 | 0.76 | 285.20 | 0.79 | 319.04 |
| LightGBM_fcstweather (exog) | 1.00 | 198.75 | 0.78 | 215.33 | 0.79 | 249.91 |
| LightGBM_redsox (exog) | 1.00 | 180.34 | 0.78 | 196.46 | 0.78 | 193.88 |
| LightGBM_weatheronly (exog) | 1.00 | 223.23 | 0.78 | 246.75 | 0.78 | 203.75 |
| MSTL_AutoETS (noexog) | 0.87 | 137.39 | 0.88 | 507.11 | 0.97 | 1117.07 |
| Moirai (exog) | 0.85 | 81.91 | 0.73 | 336.76 | 0.77 | 355.25 |
| Moirai (noexog) | 0.82 | 61.22 | 0.70 | 288.26 | 0.71 | 297.72 |
| NHITS (exog) | 0.87 | 61.64 | 0.60 | 193.99 | 0.59 | 189.99 |
| NHITS (noexog) | 0.79 | 67.76 | 0.75 | 320.20 | 0.74 | 308.89 |
| PatchTST (noexog) | 0.87 | 61.29 | 0.78 | 383.85 | 0.83 | 425.51 |
| Prophet (exog) | 0.95 | 288.87 | 0.91 | 1131.41 | 0.95 | 1208.97 |
| Prophet (noexog) | 0.90 | 291.08 | 0.91 | 1147.32 | 0.93 | 1239.06 |
| TCN (exog) | 0.74 | 72.51 | 0.68 | 261.59 | 0.67 | 251.15 |
| TCN (noexog) | 0.64 | 70.51 | 0.69 | 307.12 | 0.71 | 302.04 |
| TimesFM (noexog) | 0.87 | 80.53 | 0.75 | 295.13 | 0.78 | 313.59 |
| XGBoost (exog) | 1.00 | 189.05 | 0.77 | 205.77 | 0.78 | 202.82 |
| XGBoost (noexog) | 1.00 | 305.53 | 0.78 | 343.90 | 0.80 | 364.06 |

## 7. Trade-offs

_Fit time = wall-clock training of the final Test model, tuning and selection fits excluded. Fit-once models: one fit on 2022-2025. Refit-every-origin models (MSTL + AutoETS, baselines): time per refit and total over the 39 test origins. Deep models: one seed's Train+Val refit (runs that average 3 seeds train 3x as long in total). Foundation models are zero-shot (no fit), except ChronosBoltFT (200 fine-tuning steps on Train+Val). Inference = seconds to forecast one origin (from results/timings)._

| model | family | refit | fit s per fit | fit s total (test) | inference s / origin | hardware | interpretability | MASE h=1-24 |
|---|---|---|---|---|---|---|---|---|
| LightGBM (exog) | gradient boosting | once | 4.01 | 4.01 | 0.18 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.578 |
| LightGBM_redsox (exog) | gradient boosting | once | 3.76 | 3.76 | 0.204 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.584 |
| XGBoost (exog) | gradient boosting | once | 3.11 | 3.11 | 0.264 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.627 |
| LightGBM_fcstweather (exog) | gradient boosting | once | 12.2 | 12.2 |  | CPU | Med | 0.656 |
| LightGBM_weatheronly (exog) | gradient boosting | once | 3.77 | 3.77 | 0.184 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.687 |
| NHITS (exog) | deep learning | once | 163 | 163 | 0.000971 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.735 |
| TCN (exog) | deep learning | once | 140 | 140 | 0.00181 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.798 |
| GRU (exog) | deep learning | once | 86.5 | 86.5 | 0.00179 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.811 |
| LSTM (exog) | deep learning | once | 106 | 106 | 0.00235 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.849 |
| ChronosBoltFT (noexog) | foundation | once | 722 | 722 | 0.33 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.876 |
| ChronosBolt (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.416 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.878 |
| TimesFM (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.0907 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.894 |
| LightGBM_eventsonly (exog) | gradient boosting | once | 3.27 | 3.27 | 0.177 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.918 |
| NHITS (noexog) | deep learning | once | 54.9 | 54.9 | 0.000703 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.925 |
| TCN (noexog) | deep learning | once | 179 | 179 | 0.00171 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.973 |
| LightGBM (noexog) | gradient boosting | once | 1.59 | 1.59 | 0.145 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 0.983 |
| Moirai (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.109 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 0.987 |
| Prophet (exog) | statistical | once | 12.5 | 12.5 | 0.0315 | CPU only, Apple Silicon arm64 Mac laptop, single process | High | 1.01 |
| ARIMA_SDiff168 (exog) | statistical | once | 9.18 | 9.18 | 0.02 | CPU only, Apple Silicon arm64 Mac laptop, single process | High | 1.01 |
| MSTL_AutoETS (noexog) | statistical | every origin (39) | 0.502 | 19.6 | 0.607 | CPU only, Apple Silicon arm64 Mac laptop, single process | High | 1.02 |
| PatchTST (noexog) | deep learning | once | 249 | 249 | 0.000986 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 1.02 |
| XGBoost (noexog) | gradient boosting | once | 2.95 | 2.95 | 0.215 | CPU only, Apple Silicon arm64 Mac laptop, single process | Med | 1.05 |
| LSTM (noexog) | deep learning | once | 220 | 220 | 0.00304 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 1.06 |
| Moirai (exog) | foundation | none (zero-shot) | 0 | 0 | 3.01 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 1.06 |
| GRU (noexog) | deep learning | once | 135 | 135 | 0.00187 | CPU only, Apple Silicon arm64 Mac laptop, single process | Low | 1.07 |
| WindowAverage4w (noexog) | baseline | every origin (39) | 0.000628 | 0.0245 |  | CPU | High | 1.1 |
| Prophet (noexog) | statistical | once | 7.23 | 7.23 | 0.0165 | CPU only, Apple Silicon arm64 Mac laptop, single process | High | 1.24 |
| ARIMA_SDiff168 (noexog) | statistical | once | 0.088 | 0.088 | 0.0145 | CPU only, Apple Silicon arm64 Mac laptop, single process | High | 1.34 |
| SeasonalNaive168 (noexog) | baseline | every origin (39) | 0.000521 | 0.0203 |  | CPU | High | 1.36 |
| SeasonalNaive24 (noexog) | baseline | every origin (39) | 0.000562 | 0.0219 |  | CPU | High | 2.04 |
| Naive (noexog) | baseline | every origin (39) | 0.000263 | 0.0102 |  | CPU | High | 3.23 |

## 7b. Weather source (STRETCH): oracle vs forecast weather, LightGBM

| LightGBM weather input | test MASE h=1 | test MASE h=1-24 | test MASE h=1-168 | fall MASE h=1-168 | test MAE h=1-168 |
|---|---|---|---|---|---|
| no external inputs | 0.182 | 0.983 | 0.899 | 0.792 | 112.745 |
| forecast weather (realistic) | 0.138 | 0.656 | 0.748 | 0.586 | 93.821 |
| observed weather (oracle, upper bound) | 0.133 | 0.578 | 0.552 | 0.498 | 69.255 |

_Share of the oracle's week-ahead gain kept with forecast weather: 44%. Forecast weather = Open-Meteo Previous Runs, value for each hour issued ceil(h/24) days before it, so at most origin - 1 h (src/weather_forecast.py)._

## 8. Diebold-Mariano, h=1-24, absolute error (best model vs references)

| model | vs | n hours | DM stat | p-value |
|---|---|---|---|---|
| LightGBM (exog) | SeasonalNaive168 (noexog) | 936 | -6.944 | 0.000 |
| LightGBM (exog) | LightGBM (noexog) | 936 | -6.076 | 0.000 |
| LightGBM (exog) | LightGBM_eventsonly (exog) | 936 | -4.352 | 0.000 |
| LightGBM (exog) | LightGBM_fcstweather (exog) | 936 | -2.165 | 0.030 |
| LightGBM (exog) | LightGBM_redsox (exog) | 936 | -0.359 | 0.720 |
| LightGBM (exog) | LightGBM_weatheronly (exog) | 936 | -3.565 | 0.000 |
