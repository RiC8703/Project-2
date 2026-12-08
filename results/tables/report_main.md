| model | family | MAE h=1 | MAE h=1-24 | MAE h=1-168 | MASE h=1-168 |
|---|---|---|---|---|---|
| LightGBM (exog) | gradient boosting | 16.7 ± 19.5 | **72.4 ± 37.0** | **69.3 ± 24.0** | **0.55 ± 0.19** |
| LightGBM_redsox (exog) | gradient boosting | 17.6 ± 20.3 | 73.2 ± 38.6 | 69.9 ± 23.6 | 0.56 ± 0.19 |
| LightGBM_weatheronly (exog) | gradient boosting | 19.1 ± 21.5 | 86.1 ± 47.2 | 72.4 ± 23.9 | 0.58 ± 0.19 |
| XGBoost (exog) | gradient boosting | 19.8 ± 21.6 | 78.6 ± 44.3 | 73.6 ± 25.3 | 0.59 ± 0.20 |
| LightGBM_fcstweather (exog) | gradient boosting | 17.4 ± 19.3 | 82.2 ± 49.5 | 93.8 ± 36.3 | 0.75 ± 0.29 |
| GRU (exog) | deep learning | 27.9 ± 28.0 | 101.7 ± 54.4 | 99.7 ± 32.8 | 0.79 ± 0.26 |
| TCN (exog) | deep learning | 22.6 ± 22.8 | 100.1 ± 45.3 | 99.9 ± 31.0 | 0.80 ± 0.25 |
| NHITS (exog) | deep learning | 18.2 ± 15.2 | 92.2 ± 49.6 | 101.0 ± 43.2 | 0.81 ± 0.34 |
| LSTM (exog) | deep learning | 29.2 ± 34.7 | 106.5 ± 50.2 | 106.7 ± 31.7 | 0.85 ± 0.25 |
| ChronosBoltFT (noexog) | foundation | 16.6 ± 24.4 | 109.8 ± 77.2 | 111.4 ± 42.3 | 0.89 ± 0.34 |
| LightGBM (noexog) | gradient boosting | 22.8 ± 22.4 | 123.2 ± 80.1 | 112.7 ± 39.4 | 0.90 ± 0.31 |
| NHITS (noexog) | deep learning | 23.1 ± 20.6 | 115.9 ± 72.2 | 113.6 ± 46.1 | 0.91 ± 0.37 |
| TCN (noexog) | deep learning | 26.6 ± 24.2 | 121.9 ± 107.3 | 114.1 ± 49.5 | 0.91 ± 0.39 |
| LightGBM_eventsonly (exog) | gradient boosting | **15.6 ± 16.3** | 115.2 ± 90.4 | 114.6 ± 43.8 | 0.91 ± 0.35 |
| TimesFM (noexog) | foundation | 19.2 ± 21.4 | 112.1 ± 84.5 | 115.1 ± 45.0 | 0.92 ± 0.36 |
| GRU (noexog) | deep learning | 28.6 ± 27.0 | 133.8 ± 99.0 | 119.0 ± 47.7 | 0.95 ± 0.38 |
| ChronosBolt (noexog) | foundation | 22.9 ± 25.8 | 110.1 ± 76.8 | 119.4 ± 48.8 | 0.95 ± 0.39 |
| LSTM (noexog) | deep learning | 26.7 ± 26.9 | 132.3 ± 103.9 | 120.8 ± 53.8 | 0.96 ± 0.43 |
| PatchTST (noexog) | deep learning | 20.5 ± 20.5 | 127.6 ± 65.7 | 121.2 ± 45.1 | 0.97 ± 0.36 |
| XGBoost (noexog) | gradient boosting | 19.7 ± 24.7 | 131.4 ± 84.1 | 122.6 ± 46.8 | 0.98 ± 0.37 |
| ARIMA_SDiff168 (exog) | statistical | 28.4 ± 27.2 | 127.1 ± 98.4 | 122.8 ± 45.2 | 0.98 ± 0.36 |
| Moirai (exog) | foundation | 18.9 ± 22.1 | 133.1 ± 70.6 | 126.2 ± 43.5 | 1.01 ± 0.35 |
| Moirai (noexog) | foundation | 16.7 ± 20.8 | 123.8 ± 72.8 | 126.9 ± 47.9 | 1.01 ± 0.38 |
| WindowAverage4w (noexog) | baseline | 30.3 ± 31.6 | 138.3 ± 103.5 | 128.2 ± 45.3 | 1.02 ± 0.36 |
| Prophet (exog) | statistical | 42.7 ± 26.2 | 126.2 ± 52.3 | 132.3 ± 41.7 | 1.05 ± 0.33 |
| MSTL_AutoETS (noexog) | statistical | 37.5 ± 31.2 | 127.6 ± 71.5 | 134.0 ± 54.4 | 1.07 ± 0.43 |
| ARIMA_SDiff168 (noexog) | statistical | 30.4 ± 44.0 | 167.6 ± 112.8 | 146.3 ± 52.7 | 1.17 ± 0.42 |
| SeasonalNaive168 (noexog) | baseline | 35.4 ± 32.9 | 171.1 ± 114.0 | 147.1 ± 51.5 | 1.17 ± 0.41 |
| Prophet (noexog) | statistical | 32.1 ± 29.2 | 155.3 ± 71.1 | 148.7 ± 45.6 | 1.19 ± 0.36 |
| SeasonalNaive24 (noexog) | baseline | 154.3 ± 122.0 | 255.6 ± 124.4 | 258.6 ± 119.8 | 2.06 ± 0.96 |
| Naive (noexog) | baseline | 79.3 ± 61.2 | 404.8 ± 197.2 | 428.4 ± 168.6 | 3.42 ± 1.35 |
