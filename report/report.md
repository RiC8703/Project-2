---
title: "Forecasting Hourly Bluebikes Demand: Classical, Machine Learning, Deep Learning and Foundation Models"
subtitle: "IE7275 Machine Learning & Data Analytics, Fall 2026, Group Project 2"
author: "Rishi Hirpara, Devansh Nayak, Venkatashivsai Muppidi"
date: |
  December 10, 2026\
  Code and data: <https://github.com/RiC8703/Project-2>
abstract: |
  Bluebikes, Metro Boston's bike-share system, needs hourly demand forecasts to rebalance bikes and plan staff. We forecast system-wide hourly trips one week (168 hours) ahead, using 20.3 million trips from January 2022 to September 2026 joined with hourly weather, public holidays and a university academic calendar. On one shared rolling-origin protocol (39 weekly origins in January to September 2026, plus 13 fall-check origins in late 2025) we compare four baselines, statistical models (MSTL + ETS, Prophet, seasonal ARIMA), gradient boosting (LightGBM, XGBoost), deep learning (N-HiTS, LSTM, GRU, TCN, PatchTST) and zero-shot and fine-tuned foundation models (Chronos-Bolt, TimesFM, Moirai), each with and without external inputs. LightGBM with external inputs is both the most accurate and the most stable model: week-ahead MASE 0.55 (MAE 69 trips per hour) against 1.17 for the seasonal naive, and 0.75 when observed weather is replaced by archived weather forecasts. Without external inputs, gradient boosting, deep learning and foundation models all land in a narrow band (MASE 0.89 to 1.01), so external information, mostly weather, matters more than model class. Zero-shot foundation models beat every statistical model with no training at all, and error grows little with the horizon because weekly seasonality carries most of the signal.
---

# 1 Introduction and research questions

Bluebikes is Metro Boston's public bike-share system: hundreds of docking stations in Boston, Cambridge, Somerville and the surrounding towns. The operator moves bikes between stations so riders find a bike or an empty dock, plans field staffing and maintenance shifts, and decides where to add stations. All three decisions depend on how many trips to expect in the coming hours and days. Hourly demand is a hard series to forecast:

- it has three overlapping cycles: daily (commute peaks), weekly (weekday commuting against weekend leisure) and yearly (summer peak, winter trough);
- it reacts strongly to weather, especially rain, snow and temperature;
- holidays reshape it;
- in Boston in particular, the large student population at Northeastern, BU, Harvard, MIT and other schools shifts demand sharply at semester start, at breaks and during finals;
- the network kept growing over the study period, which adds a trend.

We forecast the **system-wide number of trips started each hour**, January 2022 to September 2026 (about 41,600 hours), one week (168 hours) ahead from every Monday. We compare four model families on one shared protocol: classical statistical models, gradient boosting, deep learning and pretrained foundation models. The research questions, from the proposal:

- **RQ1** How much do external factors (weather, public holidays, the university calendar) improve accuracy over models that use only demand history and calendar time, and how does the gain change with the horizon?
- **RQ2** Do deep learning and pretrained foundation models outperform a well-tuned gradient-boosting model and classical statistical models on this data, in both accuracy and stability across forecast weeks?
- **RQ3** How does accuracy degrade from short horizons (1 hour, 24 hours) to a long horizon (168 hours)?
- **RQ4** (stretch) Does a single global model trained across the busiest stations beat separate per-station models? Time did not allow it, so RQ4 is deferred to future work (§6); this report covers RQ1–RQ3.

# 2 Dataset and preprocessing

## 2.1 Sources

| Source | Content | Granularity | Period |
|----------------------|------------------------------|------------|------------|
| Bluebikes system data [1] (s3.amazonaws.com/hubway-data) | 57 monthly trip files, 202201 to 202609 | one row per trip | Jan 2022 to Sep 2026 |
| Open-Meteo archive API [2], Boston Logan (42.36 N, 71.01 W) | temperature, apparent temperature, precipitation, rain, snowfall, wind, humidity, cloud cover | hourly | same |
| `holidays.US(subdiv="MA")` [3] | US and Massachusetts holidays, incl. Patriots' Day | daily | 2022 to 2026 |
| Hand-built academic calendar (Northeastern, BU, Harvard, MIT published calendars) | term dates, breaks, finals, move-in weeks | daily | 2022 to 2026 |

The 57 trip files total 0.93 GB compressed and hold **20,343,973 trips**. The forecasting target is the system-wide number of trips that start in each local clock hour (`y`), split into members (`y_member`) and casual riders (`y_casual`).

## 2.2 Schema harmonization

Bluebikes switched to the Lyft-style file layout in April 2023 (15 old-layout files, 42 new-layout files). Each file's header is inspected and mapped to one schema:

| Unified column | Old layout (Jan 2022 to Mar 2023) | New layout (Apr 2023 on) |
|---|---|---|
| started_at | starttime | started_at |
| ended_at | stoptime | ended_at |
| start_station_id | start station id | start_station_id |
| member_casual | usertype (Subscriber to member, Customer to casual) | member_casual |
| rideable_type | not present (set to "unknown") | rideable_type |

File names are not uniform (202511 is `.csv.zip`, 202609 is an uncompressed `.csv`), so the download script resolves names from the S3 bucket listing. All cleaning and aggregation runs in DuckDB, without loading raw trips into pandas.

## 2.3 Cleaning

Each trip is counted under the first rule it fails:

| Rule | Trips removed | Share of raw |
|---|---:|---:|
| started_at missing or unparseable | 0 | 0.00% |
| started_at outside 2022-01-01 to 2026-09-30 | 0 | 0.00% |
| start_station_id missing | 5,040 | 0.02% |
| ended_at missing or unparseable | 0 | 0.00% |
| duration under 1 minute (including negative) | 40,734 | 0.20% |
| duration over 24 hours | 18,944 | 0.09% |
| **Kept** | **20,279,255** | **99.68%** |

Kept trips by year: 3.75M (2022), 3.66M (2023), 4.73M (2024), 4.61M (2025), 3.52M (Jan to Sep 2026).

## 2.4 Hourly series, daylight saving time and outages

- **Complete hourly index.** Counts are reindexed to every local hour from 2022-01-01 00:00 to 2026-09-30 23:00 (**41,616 hours**). The 106 hours absent from the aggregate become 0, as the proposal specifies (103 remain 0 after the DST fill below).
- **Daylight saving time.** Timestamps are local clock time. The 5 spring-forward hours do not exist and are filled by linear interpolation. The 4 fall-back hours contain two clock hours of trips and are halved. All 9 are flagged `is_dst`.
- **Outages.** A run of 3 or more consecutive zero hours between 06:00 and 22:00 is flagged `is_outage`. That flags 57 hours on 5 days, all from two blizzards in which the system shut down: 29 to 31 January 2022 (28.8 cm of snow) and 23 to 24 February 2026 (21.7 cm, one trip all day). For training only, the column `y_train` replaces flagged hours with the same hour one week earlier. Scoring always uses the observed `y`, so the 2026 blizzard counts against every model in the test period.
- **External features** are joined on the hour: calendar encodings, weather (Open-Meteo returns one value per local clock hour; the spring-forward hour is replaced by linear interpolation, the fall-back hour keeps its single value; there are no other gaps), holiday flags (`is_holiday`, `is_holiday_eve`, `is_bridge_day`) and academic flags (`n_schools_in_session` 0 to 4, `is_move_in_week`, `is_finals`). The final modeling table has 41,616 rows, 35 columns and no missing values.

## 2.5 Splits and forecast protocol

| Split | Period | Hours | Use |
|---|---|---:|---|
| Train | 2022-01-01 to 2024-12-31 | 26,304 | fitting; scalers fit here only |
| Validation | 2025-01-01 to 2025-12-31 | 8,760 | tuning, early stopping, model selection |
| Test | 2026-01-01 to 2026-09-30 | 6,552 | final numbers, after retraining on train + validation |

The split is chronological and never shuffled. Forecasts are issued at **39 origins**, every Monday 00:00 from 5 January to 28 September 2026. At each origin a model may use only hours before the origin and forecasts the next 168 hours (h = 1 is Monday 00:00 to 01:00). The last origin is scored only up to 30 September 23:00. Because the test period has no autumn, the same protocol also runs on the **13 Mondays of October to December 2025** as a separate "fall check". See figure 9.

# 3 Exploratory data analysis

![Figure 1. Daily trips and 30-day rolling mean.](../results/figures/fig01_full_series.png){width=72%}

**Figure 1.** Daily trips swing about fivefold between winter troughs (4,000 to 5,000 per day) and late-summer peaks (about 20,000 per day). Annual totals were 3.75M (2022), 3.66M (2023), 4.73M (2024) and 4.61M (2025), so the trend is a one-time jump in 2024 rather than a steady ramp. Short dips such as the 26 to 27 September 2026 rainstorm (about 112 mm, under 4,000 trips per day) are weather, not data gaps.

![Figure 2. Monthly trips by year.](../results/figures/fig02_monthly_by_year.png){width=62%}

**Figure 2.** Every year peaks in August to September and bottoms in January to February. 2024 ran 13 to 50% above 2023 in every month. 2025 and 2026 mostly stay within 10% of the prior year (exceptions: February 2025 −28%, November 2025 −13%, February 2026 −18%), which marks the 2024 growth as a level shift rather than an ongoing trend.

![Figure 3. MSTL decomposition.](../results/figures/fig03_mstl.png){width=68%}

**Figure 3.** MSTL [4] is a decomposition into several seasonal cycles plus trend. In hourly data the daily cycle dominates: its 5 to 95% range is about 1,300 trips per hour, against about 575 for the weekly cycle and 370 for the residual. In daily data the yearly cycle (about 14,600 trips per day) is roughly four times the weekly one (about 3,800).

![Figure 4. ACF and PACF of hourly trips.](../results/figures/fig04_acf_pacf.png){width=68%}

**Figure 4.** ACF is the autocorrelation function and PACF the partial autocorrelation function. Autocorrelation stays high at lags 24 (0.87), 168 (0.88) and 336 (0.85), with lag 168 slightly above lag 24. That justifies the lag set {1, 2, 3, 24, 48, 168, 336} and the 168-hour seasonal naive as the reference baseline.

![Figure 5. Hour by weekday heatmap, members and casual riders.](../results/figures/fig05_heatmap_member_casual.png){width=68%}

**Figure 5.** Members ride in weekday commuter peaks at 08:00 (about 790 trips per hour) and 17:00 (about 980). Casual riders show almost no morning peak and ride most on weekend afternoons, so the two groups have different hourly shapes.

![Figure 6. Daily trips against temperature, rain days marked.](../results/figures/fig06_temp_rain.png){width=55%}

**Figure 6.** Demand climbs steeply with temperature up to about 15 to 20 °C, is flat to 25 to 30 °C and falls above 30 °C (an inverted U). Days with at least 5 mm of rain average about 30% fewer trips (8,600 against 12,400).

![Figure 7. Academic calendar effect.](../results/figures/fig07_academic.png){width=66%}

**Figure 7.** On non-holiday weekdays with 3 to 4 schools in session, the 08:00 peak is about 60% higher than in full-break weeks (940 against 590 trips per hour). Part of that gap is seasonal, because breaks fall in summer and winter. The late-August move-in period shows a step up in demand rather than a distinct spike.

![Figure 8. Anomaly panel.](../results/figures/fig08_anomalies.png){width=68%}

**Figure 8.** The 29 January 2022 blizzard cut trips to 842 (−69% against the Saturday before), and the next day, 30 January, had none at all. Thanksgiving 2024 fell to 1,913 trips, 88% below the mean of the four previous Thursdays (15,456). That day also had 17 mm of rain, and the −76% against the previous Thursday understates the drop because that day was rainy too. July 4, 2025 fell 14% and Marathon Monday 2025 rose 8%. A model that uses only past demand cannot anticipate these days, which is why weather and holiday regressors are included.

![Figure 9. Train, validation and test split.](../results/figures/fig09_splits.png){width=68%}

**Figure 9.** The series is split chronologically into train 2022 to 2024 (26,304 hours), validation 2025 (8,760 hours) and test January to September 2026 (6,552 hours). The 13 fall-check origins of October to December 2025 sit inside validation.

**Stationarity.** ADF is the augmented Dickey-Fuller test [5] (null hypothesis: unit root). KPSS is the Kwiatkowski-Phillips-Schmidt-Shin test [6] (null hypothesis: stationary).

| Series (train) | ADF statistic | ADF p | KPSS statistic | KPSS p |
|---|---:|---:|---:|---:|
| hourly y | −2.11 | 0.24 | 5.29 | ≤ 0.01 |
| y − y(t−168) | −8.42 | < 0.001 | 0.25 | ≥ 0.10 |
| daily y | −2.28 | 0.18 | 0.75 | ≤ 0.01 |

For raw hourly trips, ADF cannot reject a unit root and KPSS rejects stationarity. After a lag-168 seasonal difference, ADF rejects and KPSS does not. So one weekly seasonal difference and no extra regular difference is indicated for ARIMA-type models.

# 4 Methodology

## 4.1 Evaluation framework
Every model writes its forecasts in one shared long format (origin, ds, h, y_hat, lo80, hi80, model, exog, fit_seconds). A shared validation function, frozen before any model was scored, checks the columns, types and the rule ds = origin + (h − 1) hours, and confirms that every origin has all 168 horizons. One evaluation script then scores every model the same way (Appendix C lists the code).

- **MAE** and **RMSE** in trips per hour.
- **sMAPE** = mean of 2|y − ŷ| / (|y| + |ŷ|), in %, excluding hours where both actual and forecast are 0. Plain MAPE is not used because overnight hours have zero or near-zero trips, which makes it undefined or explosive.
- **MASE** [7] = MAE divided by the in-sample MAE of the 168-hour seasonal naive on the training split (125.38 trips per hour). MASE < 1 means the model beats repeating last week.
- **Coverage80**: the share of actual values inside [lo80, hi80], for models that produce intervals; the ideal is 0.80.
- **Horizons**: h = 1 (one hour ahead), h = 1 to 24 (day ahead), h = 1 to 168 (week ahead), plus MAE against every h. Because origins are Mondays at 00:00, h = 1 is always the quiet midnight hour.
- **Stability**: mean ± standard deviation of each metric across the 39 test origins, per-origin boxplots, and MAE by season.
- **Significance**: the Diebold-Mariano test [8] on absolute errors for h = 1 to 24 (Newey-West variance with 23 lags and the Harvey-Leybourne-Newbold small-sample correction [9]).

## 4.2 Baselines
Four standard benchmark methods [10] are computed at every origin from the observed series before the origin. **Naive** repeats the last observed hour. **SeasonalNaive24** repeats the last 24 hours. **SeasonalNaive168** repeats the last full week. **WindowAverage4w** forecasts each hour as the mean of the same hour of the week over the previous four weeks. They need no fitting (under 0.05 s for all 52 origins) and produce no intervals. SeasonalNaive168 is the reference that every other model must beat (MASE = 1 on train by construction).

## 4.3 Statistical models
All statistical models are trained on `y_train` (outage hours imputed) and scored on raw `y`. Choices were made on validation weeks January–September 2025, so the October–December "fall check" stays out of tuning. Models that are fit once are estimated on data before 2025-10-01 for the fall-check origins, then re-estimated on Train + Validation (data before 2026-01-01) for the test origins.

**MSTL + AutoETS (no external inputs; refit at every origin).** MSTL [4] from `statsforecast` [11] with seasonal periods 24 and 168 h, and the remaining trend forecast by AutoETS (additive or multiplicative error, chosen automatically, no seasonal component). At each origin the model is refit on a trailing window ending at the origin. The window length (8, 26 or 52 weeks) and the scale (raw or `log1p`) were chosen on validation. The best was 26 weeks on the raw scale; `log1p` was clearly worse. The 80% interval comes from the ETS trend forecaster.

**Prophet (with and without external inputs; fit once, then predicts every origin).** Prophet [12] with yearly and weekly seasonality, plus two conditional daily seasonalities (Fourier order 10): one for weekdays (commute peaks) and one for weekends (midday leisure). Without these, a single daily shape would blur the two. The version with external inputs adds the Massachusetts holiday calendar (a window of ±1 day around each holiday) and regressors for temperature, temperature², precipitation, snowfall, 48-h snowfall, a rain flag, and the academic flags. A grid was searched over `changepoint_prior_scale` ∈ {0.01, 0.05, 0.2} × `seasonality_mode` ∈ {additive, multiplicative}, crossed with the target scale ∈ {log1p, raw}, which gives 12 fits per variant. Both variants chose additive seasonality on `log1p`. Without external inputs, `changepoint_prior_scale` = 0.2 won; with external inputs, 0.05 won. Multiplicative seasonality was worse in every setting. Prophet uses no lagged values of y, so a model fit once loses nothing at later origins.

**ARIMA (fit once, re-filtered at every origin).** A seasonal ARIMA with period 168 is impractical on 35k hours, so two families were fitted with `statsmodels` [13] SARIMAX on the last 52 weeks before the cutoff. (i) *Fourier*: y = Fourier terms (K = 4–6 for the 24-h cycle, K = 3–5 for the 168-h cycle) + trend + external inputs, with ARMA(p, q) errors and d = 0, as the ADF/KPSS tests indicated. (ii) *SDiff168*: the seasonal difference y − y[t−168] (D = 1 at lag 168) modeled as ARMA(p, q) plus the same-lag differences of the external inputs. The two families are needed because differencing at lag 168 cancels every Fourier term whose period divides 168, so the two approaches cannot be combined. Within each family, K and then the order (p, q) ∈ {(1,0), (2,0), (1,1), (2,1)} were chosen by AICc on the 2024 fit. Between families and between the log and raw scales, AICc is not comparable, so the choice used validation MAE. Fourier terms with K up to 6/5 cannot represent the different weekday and weekend daily shapes, and that family lost clearly. The SDiff168 family was selected, and its files are named `ARIMA_SDiff168`. At each origin the estimated parameters are kept, and the Kalman filter is re-run on the 52 weeks before the origin (`res.apply`); the model then forecasts 168 h ahead with 80% intervals.

## 4.4 Gradient boosting
**LightGBM [14] via `mlforecast` [15] (with and without external inputs).** The model is global and recursive: it predicts one hour, feeds that prediction back as a lag, and repeats for 168 steps. Features:

- lags of 1, 2, 3, 24, 48, 168 and 336 h;
- rolling mean and standard deviation over 24 and 168 h, computed on y shifted by one hour. An automated check asserts that these match the shared feature code exactly, so no current or future value leaks in;
- calendar columns: hour, day of week, month, day of year, sine/cosine encodings of each, a weekend flag, and days since 2022-01-01.

The version with external inputs adds the weather columns (temperature, apparent temperature, precipitation, rain, a rain flag, snowfall, 48-h snowfall, wind, humidity, cloud cover), the holiday flags (holiday, eve, bridge day) and the academic flags (number of the four universities in session, move-in week, finals), all passed as dynamic features. The model is fit once per period (before 2025-10-01 for the fall check, Train + Validation for test). At each origin it receives the 30 days of history before the origin and forecasts the next 168 h. Fitting a fresh model at every origin would have repeated the same fit for little benefit.

*Trend handling.* Three variants were compared on validation with default hyperparameters: (a) raw y with the trend feature; (b) y − y[t−168] (`Differences([168])`); (c) y divided by its trailing 365-day mean, with that level held at its value at the origin for the forecast week. Variant (c) had the lowest validation MAE both with and without external inputs and was used.

*Tuning.* Optuna's [16] TPE sampler (seed 42) ran 25 trials per variant on mean validation MAE over the January–September 2025 Mondays. The search space was `num_leaves` 15–255 (log scale), `learning_rate` 0.01–0.2 (log scale), `min_child_samples` 10–300 (log scale), `feature_fraction` 0.4–1.0 and `n_estimators` 200–2000 (log scale), with row subsampling fixed at 0.8 (Appendix A). The 80% interval adds the 10th and 90th percentiles of validation residuals, computed separately for each 24-hour block of the horizon.

*SHAP.* Exact TreeSHAP [17, 18] values were computed for 5,000 training rows of the final model with external inputs. Lag features dominate. The external columns account for 10% of total mean |SHAP|, because the recursive lags already carry most of the current weather signal. The lags cannot know the *coming* week's weather, which is where the external inputs earn their gain over the version without them (§5.2). Figure 4.1 shows the summary plot and the dependence on temperature.

![SHAP summary, LightGBM with external inputs](../results/figures/lgbm_shap_summary_exog.png){width=48%} ![SHAP dependence on temperature](../results/figures/lgbm_shap_dependence_temp_exog.png){width=48%}

**Figure 4.1.** Left: SHAP summary for LightGBM with external inputs; features are ordered by mean |SHAP|, and colour is the feature value. The lags at 1, 168, 24 and 336 h dominate; heavy precipitation pushes forecasts down. Right: the SHAP value of temperature against temperature, coloured by the two-week lag. The effect rises to a peak at about 20 to 25 °C and falls above 30 °C, the same inverted U as in figure 6. SHAP values are on the scale of the model target (demand relative to its trailing 365-day level).

*Ablation for RQ1.* With the same variant and hyperparameters, the model was refit with only the weather columns (`LightGBM_weatheronly`) and with only the holiday and academic columns (`LightGBM_eventsonly`). A third refit added Red Sox home-game flags to all external inputs (`LightGBM_redsox`; game day, and a window from 1 h before first pitch to 4 h after, built from Baseball-Reference schedules [29] and joined at load time). It did not improve either period, so the event flags stop at holidays and the academic calendar.

**XGBoost [19] (robustness check).** It uses the same features, recursive setup and trend variant as LightGBM, with fixed settings (depth 8, learning rate 0.05, 800 trees, subsample 0.8, column sample 0.6, `hist` tree method) and no tuning. It tests whether the LightGBM ranking depends on the library.

*Forecast weather (`LightGBM_fcstweather`).* All other runs with external inputs use observed weather for the forecast week, an "oracle" no forecaster has at the origin, so their gain is an upper bound. For a realistic estimate we pulled archived forecasts from Open-Meteo's Previous Runs API [2] (same point and variables as the observed weather): for each hour it stores the value predicted 1 to 7 days earlier. At origin O, forecast hour h takes the prediction made ceil(h/24) days before that hour, so every value was issued at most 1 h before O. Caveat: Open-Meteo does not publish each value's model-run time, so values near a 24 h boundary may come from a run finished a few hours before O that a real forecaster might not yet have downloaded. Coverage is complete for the 2025 validation, fall-check and test origins, except 13 hours of cloud cover at origin 2026-04-13, which are forward-filled. All variables exist only from 2024, so training keeps observed weather, and the tuned LightGBM is refit with no re-tuning. At each origin the 168 forecast-week weather values are replaced by the forecasts, the derived rain flag and 48-h snowfall are recomputed, and the 80% interval comes from 2025 validation residuals computed with forecast weather, so it includes weather-forecast error. Temperature forecast error grows from 1.35 °C at one day ahead to 2.92 °C at seven days.

## 4.5 Deep learning
All deep models use `neuralforecast` 3.4 [20], so they share data handling: input window 336 h (two weeks), horizon 168 h, target `log1p(y_train)` back-transformed with `expm1`, a robust (median/MAD) scaler per window, and the multi-quantile (MQ) loss for the 10/50/90 % quantiles (median = point forecast, 10–90 % = the 80 % interval). We train N-HiTS [21] and an LSTM [22] (two-layer encoder of 128 units with an MLP decoder), each in a `noexog` and an `exog` variant, plus a temporal convolutional network (TCN [23]; dilated causal convolutions with dilations 1–128, so the receptive field covers the 336 h window) in both variants, a GRU [24] (same protocol and input sets as the LSTM, exog averaged over seeds 42/43/44) in both variants, and PatchTST [25] (a Transformer over 24 h patches with 12 h stride, three encoder layers, RevIN normalization). PatchTST in `neuralforecast` accepts no external inputs at all, so it is univariate (`noexog` only); we chose it over TFT because CPU time was short and one Transformer suffices for the comparison.

*Training protocol.* Models are trained once, not per origin. For selection, a model is fit on data before 2025-10-01 with January–September 2025 held out for early stopping (patience 5 checks of 100 steps); this fit also produces the fall-check forecasts, so the fall check never influences selection. For the test origins the model is refit on 2022–2025 for the best step count found above, without early stopping. At each origin it reads only the 336 h before the origin. History inputs use `y_train` (outage hours, including the 23–24 Feb 2026 blizzard, replaced by the same hour one week earlier: past-only information); every score uses the raw `y`. N-HiTS (both variants) and the external-input LSTM and TCN are means of three seeds (42, 43, 44); the no-input LSTM and TCN and PatchTST use seed 42. TCN reuses the N-HiTS input sets unchanged (no separate selection).

*External inputs.* `neuralforecast` rescales every non-categorical input with the statistics of the 336 h input window. That inflates sparse 0/1 flags, rain and snow spikes, and slow day-of-year terms. We therefore embed all discrete inputs as categorical variables, bin rain and snow (0/light/moderate/heavy) and temperature (train-only deciles), and chose the input sets on January–September 2025 origins.

*Disclosure.* This re-encoding was not planned up front; it was triggered by looking at results that selection is supposed to leave alone. (1) With every input scaled per window ("naive scaling"), exog N-HiTS scored a fall-check MAE of 198.6 against 118.1 for noexog; we diagnosed the scaling problem from that fall-check number and moved discrete inputs to categorical embeddings. (2) That second version still scaled continuous weather; its test-period forecasts overshot to 4,339 trips/h (largest observed hour 2,749) and scored a test MASE of 1.19, worse than seasonal naive. Seeing that, we binned the weather and searched for a smaller input set. The search itself (Appendix A) was scored only on January–September 2025 origins, and the abandoned versions are kept in Appendix A, so readers can judge how much the test-period look may have helped. The final input sets are: `noexog` uses hour, day of week and month as categorical inputs; `exog` uses hour and day-of-week sin/cos plus temperature deciles, rain and snow bins, the holiday flag and the number of schools in session. Larger exog sets (all weather, holiday-eve/bridge/move-in flags) scored worse on validation, which suggests that with three years of history the networks overfit rare flags that a tree model can simply ignore. Weather enters as the observed value, i.e. as a perfect forecast, the same assumption as for the other exog models.

*Compute.* Everything ran on a CPU laptop (Apple Silicon, no GPU needed): a selection fit takes 1.5–4.5 min, a Train+Val refit 1–3 min (per seed), and forecasting all 52 origins under a second. Exact training and inference times are in the trade-off table (§5). TCN and PatchTST fits take 4–7 min (selection) and 2.5–4 min (refit).

## 4.6 Foundation models
Chronos-Bolt [26] (`amazon/chronos-bolt-base`, 205 M parameters, `chronos-forecasting` 3.0) is used zero-shot: no training or tuning on Bluebikes data. At each origin it receives the last 2,048 hours (about 12 weeks) of `y_train` before the origin as raw counts (the model scales them internally) and returns the 0.1, 0.5 and 0.9 quantiles for the next 168 hours; the median is the point forecast and the 0.1–0.9 band the 80 % interval. Bolt occasionally returns crossed quantiles, so the three are sorted before saving (quantile rearrangement). The context uses the same `y_train` rule as the deep models and scoring uses raw `y`. It cannot take external inputs, so there is only a `noexog` variant. Inference on the laptop CPU took about 0.4 s per origin, under a minute for all 52 origins, with no training cost (`fit_seconds` = 0). TimesFM 2.5 [27] (`google/timesfm-2.5-200m-pytorch`, 200 M parameters, `timesfm` 3.0.2) is run the same way: zero-shot, the same 2,048 h `y_train` context, horizon 168, input normalization on, the continuous quantile head with quantile-crossing fix; its 0.5 decile is the point forecast and the 0.1/0.9 deciles the 80 % interval. It needed about 0.1 s per origin on the laptop CPU.

*Fine-tuning and a third foundation model.* **Chronos-Bolt fine-tuned** (`ChronosBoltFT`): full fine-tune of `chronos-bolt-base` with its own quantile loss (AdamW, learning rate 1e-5, batch 32, same 2,048 h context, univariate). The step count was chosen on Train with validation loss on the January–September 2025 Mondays: the best was 200 steps, and the 40-minute CPU cap stopped the search at step 478, after the validation loss had already turned up. For the test origins the model restarts from the pretrained weights and trains 200 steps on Train + Validation (722 s). **Moirai** [28] (`Salesforce/moirai-1.1-R-base`, `uni2ts` 2.0) runs zero-shot with the same context, 100 samples summarized to the 0.1/0.5/0.9 quantiles. Patch size 32 was chosen on the 2025 validation Mondays. Its `exog` variant receives 20 known-ahead covariates (16 weather and calendar inputs plus hour and day-of-week sin/cos), the only foundation model here that accepts them.

# 5 Results

All numbers are means over the 39 test origins (January to September 2026) unless marked as the fall check.

## 5.1 Benchmark (RQ2)

**Table 5.1.** Test MAE (trips per hour) at 1 hour, 1 day and 1 week ahead, and week-ahead MASE, as mean ± standard deviation over origins. The best value in each column is in bold. MASE < 1 beats repeating last week.

| model | family | MAE h=1 | MAE h=1-24 | MAE h=1-168 | MASE h=1-168 |
|------------------------------|------------------|----------------|------------------|------------------|----------------|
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

**Table 5.1b.** Test RMSE (trips per hour) and sMAPE (%) at 1 day and 1 week ahead, best runs of each family and the two reference baselines; means over the 39 test origins.

| model | family | RMSE h=1-24 | sMAPE h=1-24 | RMSE h=1-168 | sMAPE h=1-168 |
|------------------------------|------------------|--------------:|--------------:|---------------:|---------------:|
| LightGBM (exog) | gradient boosting | **103.6** | **27.8** | **109.1** | **19.9** |
| LightGBM_fcstweather (exog) | gradient boosting | 123.5 | 28.2 | 158.2 | 24.0 |
| GRU (exog) | deep learning | 146.5 | 34.0 | 157.4 | 26.3 |
| ChronosBoltFT (noexog) | foundation | 157.3 | 33.6 | 178.8 | 28.0 |
| TimesFM (noexog) | foundation | 158.5 | 40.3 | 183.8 | 31.1 |
| LightGBM (noexog) | gradient boosting | 174.6 | 37.7 | 184.3 | 29.7 |
| ARIMA_SDiff168 (exog) | statistical | 181.1 | 38.6 | 195.7 | 29.9 |
| WindowAverage4w (noexog) | baseline | 193.7 | 38.7 | 202.0 | 30.7 |
| SeasonalNaive168 (noexog) | baseline | 240.1 | 51.4 | 242.8 | 36.7 |

- **Gradient boosting with external inputs is the clear winner.** LightGBM (exog) reaches week-ahead MASE 0.55 (MAE 69 trips per hour), against 1.17 (147) for the 168-hour seasonal naive, a 53% reduction. XGBoost (exog) is close behind (0.59). RMSE and sMAPE (table 5.1b) put LightGBM (exog) first as well, and the order of the families is the same as by MAE; only near-ties swap (TimesFM has a slightly lower week-ahead RMSE than LightGBM without external inputs, but a higher MAE and sMAPE). sMAPE is relative, so a quiet overnight hour counts as much as a commute peak; it is reported for completeness, and MASE is the main ranking metric.
- **Best per family (week-ahead MASE):** gradient boosting 0.55 (LightGBM exog; 0.75 with forecast weather, §5.2), deep learning 0.79 (GRU exog, narrowly ahead of TCN exog 0.80 and N-HiTS exog 0.81), foundation 0.89 (Chronos-Bolt fine-tuned; best zero-shot TimesFM 0.92), statistical 0.98 (ARIMA with seasonal difference, exog), baseline 1.02 (WindowAverage4w). GRU exog is the best deep or foundation model; LightGBM exog remains best overall. The deep models' exog input encoding was revised after test-period results were seen (disclosure in §4.5), so their exog scores may be slightly optimistic.
- **Zero-shot foundation models are competitive without any training.** TimesFM (0.92) and Chronos-Bolt (0.95) beat every statistical model and every baseline, and match the deep models and LightGBM *without* external inputs (0.90 to 0.97). Fine-tuning Chronos-Bolt for 200 steps lowers it to 0.89, the best model without external inputs. Moirai is weaker (1.01) and its covariates do not help (1.01 with them).
- **Statistical models barely beat the baselines.** MSTL + AutoETS (1.07) and Prophet (1.05 exog, 1.19 noexog) do not beat the four-week window average (1.02). Only ARIMA with external inputs (0.98, the lag-168 seasonally differenced variant ARIMA_SDiff168; §4.3 explains why the Fourier version was dropped) does.
- **Fall check (13 origins, October to December 2025)** gives the same order at the top: LightGBM exog 0.50, XGBoost exog 0.53, then LightGBM with forecast weather 0.59 and the deep models with exog (GRU 0.63, LSTM 0.64, TCN 0.65, N-HiTS 0.67), against 1.15 for the seasonal naive. The foundation models are weaker there (Chronos-Bolt fine-tuned 0.84, TimesFM 0.98, Moirai 0.99 noexog and 1.27 exog, Chronos 1.00).
- **Significance.** A Diebold-Mariano test on day-ahead absolute errors (936 hours) finds LightGBM (exog) better than the seasonal naive (statistic −6.9, p < 0.001) and better than LightGBM without external inputs (−6.1, p < 0.001).

## 5.2 External factors ablation (RQ1)

**Table 5.2.** Test MAE without and with external inputs, and the % improvement, for every model that ran both ways.

| model | h=1 noexog | h=1 exog | h=1 gain % | h=1-24 noexog | h=1-24 exog | h=1-24 gain % | h=1-168 noexog | h=1-168 exog | h=1-168 gain % |
|----------------|---------|---------|---------|----------|----------|----------|----------|----------|----------|
| ARIMA_SDiff168 | 30.40 | 28.45 | 6.43 | 167.65 | 127.06 | 24.21 | 146.26 | 122.79 | 16.05 |
| LSTM | 26.74 | 29.22 | -9.29 | 132.35 | 106.51 | 19.52 | 120.75 | 106.65 | 11.68 |
| GRU | 28.59 | 27.88 | 2.50 | 133.84 | 101.73 | 24.00 | 119.01 | 99.67 | 16.25 |
| LightGBM | 22.82 | 16.68 | 26.92 | 123.24 | 72.45 | 41.22 | 112.74 | 69.26 | 38.57 |
| Moirai | 16.69 | 18.86 | -12.99 | 123.77 | 133.09 | -7.53 | 126.92 | 126.17 | 0.59 |
| NHITS | 23.09 | 18.16 | 21.38 | 115.94 | 92.16 | 20.51 | 113.60 | 101.05 | 11.05 |
| Prophet | 32.07 | 42.69 | -33.12 | 155.33 | 126.15 | 18.79 | 148.68 | 132.25 | 11.05 |
| TCN | 26.59 | 22.61 | 14.97 | 121.94 | 100.07 | 17.94 | 114.09 | 99.87 | 12.46 |
| XGBoost | 19.74 | 19.85 | -0.54 | 131.44 | 78.61 | 40.19 | 122.62 | 73.65 | 39.94 |

- **External inputs help almost every model that can use them at the day-ahead and week-ahead horizons** (with observed weather; Moirai is the exception, see below). The gain is largest for the tree models (LightGBM 41% day ahead, 39% week ahead; XGBoost 40% and 40%) and smaller for ARIMA (24%, 16%), GRU (24%, 16%), N-HiTS (21%, 11%), LSTM (20%, 12%), Prophet (19%, 11%) and TCN (18%, 12%). Zero-shot Moirai gains nothing from its covariates (−8% day ahead, +1% week ahead).
- **As expected, the gain is largest one day ahead** (h = 1 to 24) for every model. At h = 1 the effect is mixed (Prophet −33%, LSTM −9%), because h = 1 is always Monday 00:00, when weather hardly matters and counts are small.
- **Weather does almost all the work.** LightGBM with only weather inputs reaches MASE 0.58, against 0.55 with all inputs and 0.91 with only calendar events (holidays, academic terms), which is no better than no external inputs (0.90). Events still add a small, significant gain on top of weather (Diebold-Mariano full vs weather-only, p < 0.001). The Red Sox home-game flag adds nothing (p = 0.72).
- **With real forecasts the weather gain shrinks but most of the ranking holds** (table 5.2b). LightGBM with archived forecast weather reaches week-ahead MASE 0.75, against 0.55 with observed weather (the upper bound) and 0.90 without external inputs: it keeps 44% of the oracle's gain and is still the best model overall. The loss grows with lead time, as the weather forecasts degrade: at h = 1 it is almost unchanged (0.138 vs 0.133), one day ahead 0.66 vs 0.58, and by day 7 its MAE (124) is close to that of the model without external inputs (128). The 80% interval still covers 79% of hours. Fall check: 0.59 vs 0.50.

**Table 5.2b.** LightGBM with three weather inputs: MASE by horizon (test; fall check week ahead) and test week-ahead MAE.

| LightGBM weather input | test MASE h=1 | test MASE h=1-24 | test MASE h=1-168 | fall MASE h=1-168 | test MAE h=1-168 |
|--------------------------------|---------|---------|---------|---------|---------|
| no external inputs | 0.182 | 0.983 | 0.899 | 0.792 | 112.745 |
| forecast weather (realistic) | 0.138 | 0.656 | 0.748 | 0.586 | 93.821 |
| observed weather (oracle, upper bound) | 0.133 | 0.578 | 0.552 | 0.498 | 69.255 |

- **Weather-extreme weeks show the effect most clearly.** In the rainstorm week (about 112 mm on 26 to 27 September 2026), the models without external inputs forecast a normal weekend of about 1,000 to 1,500 trips per hour at peak, while actual demand stayed under 300. LightGBM with external inputs follows the drop.

![Figure 5.1. Rainstorm week: actual against the best model of each family.](../results/figures/eval_overlay_2026_09_21.png){width=74%}

## 5.3 Horizon (RQ3)

![Figure 5.2. Test MAE by horizon, best model per family.](../results/figures/eval_horizon_curve.png){width=66%}

**Table 5.3.** Test MAE by forecast day (day 1 = h 1 to 24, Monday; day 7 = h 145 to 168, Sunday), selected models.

| model | day 1 | day 2 | day 3 | day 4 | day 5 | day 6 | day 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (exog) | 72 | 73 | 63 | 70 | 71 | 72 | 62 |
| N-HiTS (exog) | 92 | 103 | 101 | 104 | 91 | 103 | 107 |
| TimesFM (noexog) | 112 | 119 | 97 | 100 | 109 | 133 | 132 |
| LightGBM (noexog) | 123 | 120 | 95 | 103 | 96 | 124 | 128 |
| SeasonalNaive168 | 171 | 165 | 118 | 133 | 116 | 161 | 157 |

- **Error does not grow steadily with the horizon.** Most of the error is in the commuter peaks (08:00 and 17:00) and the weekend afternoons, and it repeats with the daily cycle (figure 5.2). Because the weekly pattern carries so much of the signal, a model that captures it is almost as accurate on day 7 as on day 1.
- **With external inputs the error stays flat across the week**: LightGBM exog runs 62 to 73 trips per hour on every day. **Without them, the weekend days (6 and 7) get worse** (LightGBM noexog 95 to 103 midweek against 124 to 128 at the weekend; TimesFM 97 to 109 against 132 to 133). Weekend demand is mostly casual riders and depends strongly on weather.
- **Mondays and Tuesdays are hard for every model.** The test period has five Monday holidays (Martin Luther King Jr. Day, Presidents' Day, Patriots' Day, Memorial Day, Labor Day) and the February 2026 blizzard began on a Monday, so the seasonal naive's error on day 1 (171) is far above its day 3 (118).
- **ARIMA without external inputs collapses to the seasonal naive.** From day 3 on, its MAE equals the seasonal naive's exactly: after the lag-168 difference, its forecast reverts to last week's values.

## 5.4 Stability

![Per-origin week-ahead MAE](../results/figures/eval_origin_boxplot.png){width=40%} ![Week-ahead MAE by season](../results/figures/eval_season_heatmap.png){width=46%}

**Figure 5.3 (left).** Per-origin week-ahead MAE. **Figure 5.4 (right).** Week-ahead MAE by season.

- **The best model is also the most stable.** The standard deviation of week-ahead MAE across origins is 24 trips per hour for LightGBM exog, against 52 for the seasonal naive and 31 to 54 for the deep and foundation models (table 5.1).
- **Every model is most accurate in winter and least accurate in September 2026** (LightGBM exog: 51 winter, 63 spring, 79 summer, 93 September). Volume is lowest in winter and highest in September, and September also contains the rainstorm. Models without external inputs lose most in September (LightGBM noexog 171, LSTM noexog 228).

## 5.5 Uncertainty

80% prediction intervals (week ahead, test).

- **Close to the nominal 80%:** the tree models (LightGBM 0.77 to 0.79, XGBoost 0.78 to 0.80), with the narrowest intervals (mean width about 190 trips per hour with exog, 300 without). TimesFM (0.78) and PatchTST (0.83) are also close.
- **Too narrow (under-coverage):** N-HiTS exog (0.59), TCN (0.67 to 0.71), LSTM (0.67 to 0.70), GRU (0.67 to 0.73), Moirai (0.71 to 0.77), Chronos-Bolt (0.68; 0.73 fine-tuned). LightGBM with forecast weather keeps 0.79.
- **Too wide (over-coverage):** Prophet (0.93 to 0.95) and MSTL + AutoETS (0.97), whose intervals are 1,100 to 1,240 trips per hour wide, about six times the tree models'.
- At h = 1 the tree models cover 100% of Monday-midnight hours; that hour is small and stable.

## 5.6 Trade-offs

**Table 5.4.** Training time, inference time per origin and interpretability against day-ahead MASE, one or two runs per model.

_Fit time = wall-clock training of the final Test model, tuning and selection fits excluded. Fit-once models: one fit on 2022-2025. Refit-every-origin models (MSTL + AutoETS, baselines): time per refit and total over the 39 test origins. Deep models: one seed's Train+Val refit (runs that average 3 seeds train 3x as long in total). Foundation models are zero-shot (no fit), except ChronosBoltFT (200 fine-tuning steps on Train+Val). Inference = seconds to forecast one origin; for the baselines the forecast is the whole computation, so it equals the time per refit. † Not timed separately: the same fitted model as LightGBM (exog), with the forecast-week weather swapped in._ All runs used a laptop CPU (Apple Silicon); no GPU._

| model | family | refit | fit s per fit | fit s total (test) | inference s / origin | interpretability | MASE h=1-24 |
|--------------------------|----------------|--------------|---------|----------|----------|---------------|----------|
| LightGBM (exog) | gradient boosting | once | 4.01 | 4.01 | 0.18 | Med | 0.578 |
| XGBoost (exog) | gradient boosting | once | 3.11 | 3.11 | 0.264 | Med | 0.627 |
| LightGBM_fcstweather (exog) | gradient boosting | once | 12.2 | 12.2 | † | Med | 0.656 |
| NHITS (exog) | deep learning | once | 163 | 163 | 0.000971 | Low | 0.735 |
| TCN (exog) | deep learning | once | 140 | 140 | 0.00181 | Low | 0.798 |
| GRU (exog) | deep learning | once | 86.5 | 86.5 | 0.00179 | Low | 0.811 |
| LSTM (exog) | deep learning | once | 106 | 106 | 0.00235 | Low | 0.849 |
| ChronosBoltFT (noexog) | foundation | once | 722 | 722 | 0.33 | Low | 0.876 |
| ChronosBolt (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.416 | Low | 0.878 |
| TimesFM (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.0907 | Low | 0.894 |
| LightGBM (noexog) | gradient boosting | once | 1.59 | 1.59 | 0.145 | Med | 0.983 |
| Moirai (noexog) | foundation | none (zero-shot) | 0 | 0 | 0.109 | Low | 0.987 |
| Prophet (exog) | statistical | once | 12.5 | 12.5 | 0.0315 | High | 1.01 |
| ARIMA_SDiff168 (exog) | statistical | once | 9.18 | 9.18 | 0.02 | High | 1.01 |
| MSTL_AutoETS (noexog) | statistical | every origin (39) | 0.502 | 19.6 | 0.607 | High | 1.02 |
| PatchTST (noexog) | deep learning | once | 249 | 249 | 0.000986 | Low | 1.02 |
| Moirai (exog) | foundation | none (zero-shot) | 0 | 0 | 3.01 | Low | 1.06 |
| WindowAverage4w (noexog) | baseline | every origin (39) | 0.000628 | 0.0245 | 0.000628 | High | 1.1 |
| SeasonalNaive168 (noexog) | baseline | every origin (39) | 0.000521 | 0.0203 | 0.000521 | High | 1.36 |

- **Accuracy against complexity.** The most accurate models (LightGBM, XGBoost) fit in 3 to 4 seconds on a laptop CPU (plus about 20 minutes of one-off Optuna tuning) and forecast an origin in about 0.2 seconds. The deep models take 1 to 4 minutes per fit on the same CPU (per seed: LSTM exog 106 s, N-HiTS exog 163 s, PatchTST 249 s; N-HiTS averages three seeds) and are less accurate. The zero-shot foundation models need no training and forecast in 0.1 to 0.4 seconds per origin (Moirai with covariates 3 s); fine-tuning Chronos-Bolt costs 12 minutes on the CPU for a 7% gain. Only Moirai accepts external inputs, and they do not help it. Prophet and ARIMA with external inputs fit in 9 to 13 seconds but gain little; MSTL + AutoETS refits at every origin (0.5 s per refit, 20 s over the test period).
- **Interpretability against scalability.** Statistical models are fully interpretable but least accurate. LightGBM offers a middle ground: SHAP attributes its predictions to lags, calendar and weather (§4.4). Deep and foundation models are the least transparent. For one system-wide series, LightGBM with weather inputs gives the best accuracy, stability and calibrated intervals for the least compute.

# 6 Discussion

**Insights.**

1. **External information matters more than model class.** Adding weather and calendar inputs cut LightGBM's week-ahead error by 39%. Every model *without* external inputs, from gradient boosting to deep learning to 200M-parameter foundation models, lands in a narrow band (MASE 0.89 to 1.01). With real weather forecasts instead of observed weather the gain is smaller (MASE 0.75 instead of 0.55) but still the largest single improvement.
2. **Weather is the external factor that counts.** It explains almost all of the gain. Holidays and academic terms add a small but significant improvement, and Red Sox home games add nothing measurable.
3. **Gradient boosting won on every criterion we measured**: accuracy at all three horizons, stability across origins and seasons, interval calibration and compute cost. Deep models with external inputs were second (GRU, TCN, N-HiTS, LSTM at MASE 0.79 to 0.85), only after re-encoding their inputs (§4.5). With every input scaled per window, as `neuralforecast` does by default, external inputs made N-HiTS worse, not better.
4. **Zero-shot foundation models are a strong default.** With no training they beat all statistical models and baselines (TimesFM, Chronos-Bolt; Moirai roughly ties the window average). They are a sensible first model when no feature pipeline exists, and a short fine-tune (Chronos-Bolt, 0.95 to 0.89) makes them the best univariate option.
5. **The horizon matters less than expected.** Strong weekly seasonality keeps week-ahead error close to day-ahead error. The real difficulty is weather-driven weekends, Monday holidays and storms.

**Limitations.**

- **Oracle weather.** The main exog results use *observed* weather for the forecast week and are an upper bound. The forecast-weather rerun of LightGBM (§5.2) measures the realistic value, MASE 0.75 against 0.55, with the gap growing with the horizon. Only LightGBM was rerun, so the other exog scores remain upper bounds. Archived forecasts with every variable exist only from 2024, so training kept observed weather. Open-Meteo does not publish each value's model-run time, so a few hours of the newest forecasts may postdate what was downloadable at the origin.
- **Network growth.** Demand rose about 30% in 2024 and then levelled off. Models were trained on 2022 to 2025 and tested on a level they had seen, so a new expansion step would hurt every model, especially the tree models, which cannot extrapolate.
- **One aggregated series.** Only the system-wide count is modeled, so station-level demand (RQ4) is not addressed.
- **Limited tuning and seeds.** Deep models were trained on CPU with light tuning (input sets chosen on Jan–Sep 2025; architecture and learning rates left at standard values). N-HiTS (both variants) and the external-input LSTM and TCN are means of three seeds (42, 43, 44); the no-input LSTM and TCN and PatchTST use a single seed (42), so their numbers carry seed noise: across seeds the test week-ahead MAE varied with a standard deviation of 1.8–4.1 trips/h for N-HiTS and TCN but 9.4 for the external-input LSTM (one seed scored 122 against 105–107 for the other two). Averaging the seeds' forecasts also lowers the error relative to single seeds (TCN exog: 99.9 for the 3-seed mean against 103–107 for single seeds). Their ranking could change with more tuning.
- **Season coverage.** The test period has no autumn. The fall check (October to December 2025) covers it partly, and it agrees with the test ranking.
- **Horizon convention.** h = 1 is always Monday midnight, so the 1-hour-ahead numbers describe a quiet hour, not a typical one.

**Future work.** Station-level global models with hierarchical reconciliation from stations to municipalities to the system (RQ4); training on forecast weather once enough archived forecasts exist, and rerunning the deep models with forecast weather; fine-tuning TimesFM and fine-tuning Moirai with covariates; multi-seed runs for the remaining single-seed deep models.

# References

[1] Bluebikes. *System Data* (monthly trip histories). <https://bluebikes.com/system-data>; files at <https://s3.amazonaws.com/hubway-data/>. Accessed 2026.

[2] Zippenfenig, P. (2023). *Open-Meteo.com Weather API* (Historical Weather and Previous Runs APIs). Zenodo. <https://doi.org/10.5281/zenodo.7970649>

[3] *holidays*: a Python library for country- and subdivision-specific public holidays. <https://github.com/vacanza/holidays>

[4] Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns. arXiv:2107.13462.

[5] Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.

[6] Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics*, 54(1–3), 159–178.

[7] Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.

[8] Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

[9] Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.

[10] Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. <https://otexts.com/fpp3/>

[11] Garza, F., Mergenthaler Canseco, M., Challú, C., & Olivares, K. G. (2022). StatsForecast: Lightning fast forecasting with statistical and econometric models. PyCon Salt Lake City. <https://github.com/Nixtla/statsforecast>

[12] Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37–45.

[13] Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.

[14] Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.

[15] Nixtla. *mlforecast*: Scalable machine learning for time series forecasting. <https://github.com/Nixtla/mlforecast>

[16] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631.

[17] Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.

[18] Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.

[19] Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

[20] Olivares, K. G., Challú, C., Garza, F., Mergenthaler Canseco, M., & Dubrawski, A. (2022). NeuralForecast: User friendly state-of-the-art neural forecasting models. PyCon Salt Lake City. <https://github.com/Nixtla/neuralforecast>

[21] Challu, C., et al. (2023). N-HiTS: Neural hierarchical interpolation for time series forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(6), 6989–6997.

[22] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

[23] Bai, S., Kolter, J. Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271.

[24] Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724–1734.

[25] Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with Transformers. *International Conference on Learning Representations (ICLR)*.

[26] Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. *Transactions on Machine Learning Research*.

[27] Das, A., Kong, W., Sen, R., & Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. *International Conference on Machine Learning (ICML)*.

[28] Woo, G., Liu, C., Kumar, A., Xiong, C., Savarese, S., & Sahoo, D. (2024). Unified training of universal time series forecasting transformers. *International Conference on Machine Learning (ICML)*.

[29] Sports Reference. *Baseball-Reference.com*, Boston Red Sox season schedules 2022–2026. <https://www.baseball-reference.com>

# Appendix

## A. Hyperparameters

**Devansh: statistical and gradient-boosting models** (chosen on validation, January–September 2025)

| Model | Variant | Hyperparameters |
|---|---|---|
| MSTL + AutoETS | no external inputs | seasons (24, 168); AutoETS trend (ZZN); 26-week trailing window; raw scale; refit per origin |
| Prophet | no external inputs | changepoint_prior_scale 0.2; additive; log1p; weekday/weekend daily seasonality (order 10) |
| Prophet | external inputs | changepoint_prior_scale 0.05; additive; log1p; MA holidays ±1 day; 9 regressors |
| ARIMA_SDiff168 | no external inputs | (y − y[t−168]) ~ ARMA(1,1), raw scale, last 52 weeks; Fourier family rejected on validation MAE |
| ARIMA_SDiff168 | external inputs | (y − y[t−168]) ~ ARMA(2,0) + lag-168-differenced external inputs, log1p, last 52 weeks |
| LightGBM | no external inputs | ratio-to-365-day-level target; num_leaves 47; learning_rate 0.0145; min_child_samples 14; feature_fraction 0.42; n_estimators 801 |
| LightGBM | external inputs | ratio-to-365-day-level target; num_leaves 212; learning_rate 0.0432; min_child_samples 24; feature_fraction 0.54; n_estimators 772 |
| XGBoost | both | ratio target; max_depth 8; learning_rate 0.05; n_estimators 800; subsample 0.8; colsample_bytree 0.6 |
| LightGBM_fcstweather | external inputs (forecast weather) | same as LightGBM external inputs, no re-tuning; forecast-week weather from Open-Meteo Previous Runs, issued ≤ origin − 1 h |

**Venkat: deep learning and foundation models** (chosen on validation, January–September 2025)

| Model | Variant | Hyperparameters |
|---|---|---|
| N-HiTS | both | input 336 h; h 168; 3 stacks, MLP 2×512; n_pool_kernel_size [2,2,1]; n_freq_downsample [168,24,1]; lr 1e-3; batch 32, 256 windows; MQ loss (10/50/90 %); robust scaler; log1p; seeds 42/43/44 averaged |
| N-HiTS | no external inputs | calendar categorical (hour, day of week, month); best steps 1,100–1,200 |
| N-HiTS | external inputs | hour/dow sin/cos + temperature deciles, rain bin, snow bin, holiday, schools in session; best steps 2,700–2,800 |
| LSTM | both | input 336 h; encoder 2×128; MLP decoder 2×128; lr 1e-3; batch 32; MQ loss; robust scaler; log1p; seed 42 (no exog), seeds 42/43/44 averaged (exog); same input sets as N-HiTS; best steps 500 (no exog) / 300–400 (exog) |
| Chronos-Bolt | no external inputs | amazon/chronos-bolt-base, zero-shot; context 2,048 h of y_train; quantiles 0.1/0.5/0.9 (sorted) |
| TCN | both | input 336 h; kernel 2; dilations 1–128; encoder 128; MLP decoder 2×128; lr 1e-3; MQ loss; robust scaler; log1p; seed 42 (no exog), seeds 42/43/44 averaged (exog); N-HiTS input sets; best steps 700 (no exog) / 500–600 (exog) |
| PatchTST | no external inputs (univariate) | input 336 h; patch 24, stride 12; 3 encoder layers, 8 heads, hidden 128, FF 256; RevIN; lr 1e-4; 256 windows; MQ loss; robust scaler; log1p; seed 42; best step 2,800 |
| GRU | both | input 336 h; same protocol and input sets as LSTM; MQ loss; robust scaler; log1p; seed 42 (no exog), seeds 42/43/44 averaged (exog) |
| Chronos-Bolt FT | no external inputs | chronos-bolt-base full fine-tune; AdamW lr 1e-5; batch 32; grad clip 1; 200 steps (chosen on Jan–Sep 2025 val loss, CPU cap 40 min); context 2,048 h |
| Moirai | both | Salesforce/moirai-1.1-R-base (uni2ts 2.0), zero-shot; context 2,048 h; patch 32; 100 samples → 0.1/0.5/0.9; exog: 20 known-ahead covariates |
| TimesFM | no external inputs | google/timesfm-2.5-200m-pytorch (timesfm 3.0.2), zero-shot; context 2,048 h of y_train; normalize_inputs; continuous quantile head; fix_quantile_crossing; deciles 0.1/0.5/0.9 |

*Abandoned exog encodings for N-HiTS (seed 42), kept for transparency (§4.5 disclosure):*

| Version | Encoding | Jan–Sep 2025 MAE (selection) | Fall-check MAE | Test MAE / MASE (h 1–168) |
|---|---|---|---|---|
| v0 naive scaling | all 16 external inputs + calendar sin/cos scaled per window | not run | 198.6 | not run |
| v1 categorical flags | flags categorical, weather continuous (scaled per window) | 130.2 | 133.2 | 149.5 / 1.19 |
| E3 | all inputs binned/categorical | 160.1 | not run | not run |
| E4 | v-final set with categorical calendar | 135.6 | not run | not run |
| E5 | E4 + holiday-eve, bridge-day, move-in flags | 149.1 | not run | not run |
| **final (E2)** | sin/cos calendar + temp deciles, rain/snow bins, holiday, schools | **121.3** | 93.8 | 106.1 / 0.85 (seed 42) |
| noexog reference | categorical calendar | 124.5 (sin/cos calendar: 129.0) | 118.1 | 120.2 / 0.96 (seed 42) |

## B. Team contributions

- **Rishi Hirpara:** project setup, data acquisition and cleaning (`src/data.py`), shared evaluation framework (`src/evaluate.py`), baselines, EDA, evaluation pipeline (`src/report_eval.py`), archived weather forecasts (`src/weather_forecast.py`), report §2, §3 and §5.
- **Devansh Nayak:** external features (`src/features.py`), external data pulls (Open-Meteo weather, holidays, hand-built academic calendar), statistical models (MSTL + AutoETS, Prophet, ARIMA), gradient boosting (LightGBM, XGBoost), SHAP and the RQ1 feature ablation (`src/models_stat.py`, `src/models_arima.py`, `src/models_lgbm.py`), the forecast-weather LightGBM (`src/models_lgbm_fcst.py`), report §4.3 and §4.4.
- **Venkatashivsai Muppidi:** deep learning (N-HiTS, LSTM, TCN, PatchTST, GRU) and foundation models (Chronos-Bolt zero-shot and fine-tuned, TimesFM, Moirai) in the notebook `venkat_dl_foundation.ipynb` and `src/moirai/` (Colab- and CPU-ready, provisional-data switch, checkpointing), the per-window-scaling diagnosis and categorical exog encoding, report §4.5 and §4.6.

## C. Code and data availability

All code, tables and figures are in the project repository, <https://github.com/RiC8703/Project-2>; its `README.md` explains how to rerun everything. The raw trip files and the forecast files are too large for the repository; the README gives the commands that rebuild them.

| Path | Content |
|---|---|
| `IE7275_Project2_Bluebikes.ipynb` | final notebook: every step from data loading to the results tables |
| `src/data.py` | download, schema harmonization, cleaning, hourly aggregation (DuckDB) |
| `src/features.py` | weather, holiday and academic-calendar features |
| `src/evaluate.py` | shared metrics, forecast origins and forecast-file validation (frozen) |
| `src/baselines.py`, `src/models_stat.py`, `src/models_arima.py` | baselines; MSTL + AutoETS and Prophet; ARIMA |
| `src/models_lgbm.py`, `src/models_lgbm_fcst.py` | LightGBM and XGBoost, SHAP, ablations; forecast-weather LightGBM |
| `src/weather_forecast.py` | archived Open-Meteo weather forecasts |
| `notebooks/venkat_dl_foundation.ipynb`, `src/moirai/` | deep learning and foundation models |
| `src/report_eval.py` | every results table and evaluation figure |
| `results/forecasts/` | one forecast file per run: `{model}__{exog|noexog}.parquet` |
| `results/tables/` | full tables behind section 5 (all metrics, all runs, per-origin scores, fall check, horizon by day, intervals, trade-offs) |
| `results/tuning/` | tuning and model-selection logs (Optuna trials, trend-variant check, ARIMA and Prophet grids) |
