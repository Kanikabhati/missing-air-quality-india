
# Missing Air Quality Data in India: Gap-Length Stratified Imputation

## Problem

India's CPCB air quality monitoring network suffers from frequent missing data due to equipment failures, power outages, and transmission interruptions. Existing imputation studies often evaluate methods on pre-cleaned datasets or report a single overall error, rather than evaluating performance across real-world gap lengths, seasons, and station missingness levels.

## Data

Real hourly CPCB data (Kaggle `rohanrao/air-quality-data-in-india`, `station_hour.csv`).

- **Main benchmark:** 10 Delhi stations spanning **1.29% to 55.27%** PM2.5 missingness.
- **Deep-dive case studies:** 3 Delhi stations with contrasting missingness:

| Station | Total hours | Missing PM2.5 | Missing % |
| ------- | ----------- | ------------- | --------- |
| DL027   | 21,134      | 435           | 2.06%     |
| DL007   | 48,192      | 20,480        | 42.50%    |
| DL014   | 48,128      | 26,600        | 55.27%    |

Variables: `PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, AQI` + temporal features (`hour`, `month`, `dayofweek`).

## Methods

Five imputation approaches evaluated on PM2.5:

1. **Mean imputation** (baseline)
2. **Forward-fill** (baseline)
3. **Linear interpolation** (time-local)
4. **KNN imputation** (k=5, multivariate)
5. **MICE-style iterative imputation** (`IterativeImputer`, max_iter=10, single stochastic imputation)

Gap lengths tested: **Short (2h), Medium (12h), Long (48h)** inside observed blocks. Evaluation: **MAE and RMSE (mean ± SD)**. Robustness: PM10 target, 4th station (DL013), real-gap adjacency test, 10-station benchmark, Wilcoxon signed-rank tests, 5-seed MICE stability, seasonal stratification (Winter vs. Non-Winter), and MNAR peak-failure stress test.

## Key Findings (3-Station Main Table — MAE)

| Station | Gap    | Mean  | ForwardFill | Linear          | KNN            | MICE            |
| ------- | ------ | ----- | ----------- | --------------- | -------------- | --------------- |
| DL027   | Short  | 36.67 | 26.08       | **13.50** | 21.70          | 17.14           |
| DL027   | Medium | 49.41 | 42.30       | 30.37           | 26.63          | **15.14** |
| DL027   | Long   | 34.00 | 52.85       | 36.31           | 18.58          | **14.79** |
| DL007   | Short  | 38.79 | 26.35       | **27.27** | 32.03          | 28.53           |
| DL007   | Medium | 42.54 | 37.64       | 27.18           | 18.79          | **18.53** |
| DL007   | Long   | 42.95 | 60.83       | 47.39           | 34.76          | **23.20** |
| DL014   | Short  | 46.54 | 25.08       | 14.93           | **9.39** | 9.69            |
| DL014   | Medium | 42.73 | 53.06       | 37.92           | 15.66          | **13.52** |
| DL014   | Long   | 34.72 | 48.74       | 44.37           | 17.70          | **14.29** |



## XGBoost vs Classical Methods (MAE)

| Station | Gap    | Linear | KNN   | MICE            | XGBoost         |
| ------- | ------ | ------ | ----- | --------------- | --------------- |
| DL007   | Short  | 27.27  | 32.18 | 25.70           | **24.97** |
| DL007   | Medium | 27.18  | 18.62 | **18.33** | 20.03           |
| DL007   | Long   | 47.39  | 34.51 | **23.41** | 33.01           |
| DL014   | Short  | 14.93  | 9.10  | 9.62            | **8.43**  |
| DL014   | Medium | 37.92  | 15.55 | **12.59** | 13.22           |
| DL014   | Long   | 44.37  | 17.61 | **13.95** | 14.57           |
| DL027   | Short  | 13.50  | 21.55 | 16.38           | **12.36** |
| DL027   | Medium | 30.37  | 27.56 | **14.69** | 15.92           |
| DL027   | Long   | 36.31  | 18.40 | 14.93           | **14.90** |

**Conclusion:** XGBoost dominates short gaps (2h), MICE dominates medium and long gaps (12h, 48h). Linear interpolation is no longer competitive once a modern ML baseline is included.

## 10-Station Benchmark (Overall Average MAE)

| Gap Type     | Linear          | KNN   | MICE            | Winner           |
| ------------ | --------------- | ----- | --------------- | ---------------- |
| Short (2h)   | **10.86** | 17.42 | 16.79           | **Linear** |
| Medium (12h) | 31.30           | 22.16 | **18.61** | **MICE**   |
| Long (48h)   | 44.37           | 25.48 | **21.07** | **MICE**   |

## Statistical Significance (Wilcoxon Signed-Rank Tests, n=200 pairs/cell)

| GapType | Comparison     | Mean Diff (MAE) | p-value  | Significant (0.05)  |
| ------- | -------------- | --------------- | -------- | ------------------- |
| Short   | MICE vs Linear | +5.922          | 2.83e-06 | Yes (Linear better) |
| Short   | MICE vs KNN    | -0.632          | 0.8759   | No (tied)           |
| Medium  | MICE vs Linear | -12.698         | 1.39e-15 | Yes (MICE better)   |
| Medium  | MICE vs KNN    | -3.555          | 6.57e-05 | Yes (MICE better)   |
| Long    | MICE vs Linear | -23.299         | 3.32e-27 | Yes (MICE better)   |
| Long    | MICE vs KNN    | -4.405          | 3.62e-09 | Yes (MICE better)   |

**MICE 5-Seed Stability:** Standard deviation across 5 random seeds is 2–5 MAE units, far smaller than the 12–23 MAE method differences — results are not lucky seed artifacts.

## Real-Gap Adjacency Validation (around genuine CPCB outages)

| Station | Method | N Tests | MAE Mean        | RMSE Mean       |
| ------- | ------ | ------- | --------------- | --------------- |
| DL027   | Linear | 20      | 31.39           | 33.54           |
| DL027   | KNN    | 20      | 20.98           | 23.46           |
| DL027   | MICE   | 20      | **15.07** | **16.14** |
| DL007   | Linear | 20      | 37.19           | 44.86           |
| DL007   | KNN    | 20      | 37.07           | 43.71           |
| DL007   | MICE   | 20      | **31.82** | **38.66** |
| DL014   | Linear | 20      | 53.60           | 58.27           |
| DL014   | KNN    | 20      | 28.06           | 32.12           |
| DL014   | MICE   | 20      | **27.03** | 33.13           |

## Additional Robustness: Seasonal Stratification (MAE)

| Season                | Gap          | Linear         | KNN   | MICE            |
| --------------------- | ------------ | -------------- | ----- | --------------- |
| Non-Winter (Mar–Oct) | Short (2h)   | **8.92** | 10.50 | 9.56            |
| Non-Winter (Mar–Oct) | Medium (12h) | 31.52          | 17.47 | **13.67** |
| Non-Winter (Mar–Oct) | Long (48h)   | 26.16          | 15.74 | **13.10** |
| Winter (Nov–Feb)     | Short (2h)   | 19.65          | 18.38 | **18.27** |
| Winter (Nov–Feb)     | Medium (12h) | 41.04          | 29.97 | **16.78** |
| Winter (Nov–Feb)     | Long (48h)   | 67.01          | 32.19 | **23.63** |

## MNAR Peak-Failure Stress Test (MAE)

| Gap          | Linear | KNN   | MICE            |
| ------------ | ------ | ----- | --------------- |
| Short (2h)   | 16.05  | 19.81 | **14.18** |
| Medium (12h) | 42.37  | 29.08 | **16.06** |
| Long (48h)   | 63.78  | 37.09 | **25.47** |

**Key Takeaway:** Under MNAR (sensor failure during high pollution), **MICE wins at every gap length, including 2h**. In winter, linear interpolation degrades severely even on short gaps.

## Practical Recommendation Matrix

- **Short gap (2h) + clean station + non-winter** → **Linear interpolation**
- **Short gap (2h) + winter OR high missingness** → **KNN or MICE**
- **Any gap ≥12h (Medium/Long)** → **MICE**
- **Sensor failure during pollution peaks (MNAR)** → **MICE**

## Limitations & Future Work

- Delhi-only scope; generalisation to other Indian cities and pollutants needs testing.
- Single stochastic MICE (`IterativeImputer`), not full multiple imputation with Rubin's rules pooling.
- MNAR tests simulate peak-only failure; true sensor failure mechanisms may be more complex.
- High variance across real gaps reflects heterogeneous sensor failure modes.
- Future work: full MI with m=5, deep-learning imputation baselines, multi-city expansion.

## Reproducibility

- Python 3.14, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `scipy`.
- Scripts run in order: `step1_get_data.py` → `step10_seasonal_mnar.py`; full benchmark completes in under 2 minutes.
- Raw data (`station_hour.csv`, `three_stations_hourly.csv`) excluded via `.gitignore`; download via `kagglehub.dataset_download("rohanrao/air-quality-data-in-india")`.

## License

MIT License for code.
