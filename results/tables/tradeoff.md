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
