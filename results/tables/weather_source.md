| LightGBM weather input | test MASE h=1 | test MASE h=1-24 | test MASE h=1-168 | fall MASE h=1-168 | test MAE h=1-168 |
|---|---|---|---|---|---|
| no external inputs | 0.182 | 0.983 | 0.899 | 0.792 | 112.745 |
| forecast weather (realistic) | 0.138 | 0.656 | 0.748 | 0.586 | 93.821 |
| observed weather (oracle, upper bound) | 0.133 | 0.578 | 0.552 | 0.498 | 69.255 |

_Share of the oracle's week-ahead gain kept with forecast weather: 44%. Forecast weather = Open-Meteo Previous Runs, value for each hour issued ceil(h/24) days before it, so at most origin - 1 h (src/weather_forecast.py)._
