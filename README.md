
# Missing Air Quality Data in India: Gap-Length Stratified Imputation

## Problem

India's CPCB air quality monitoring network suffers from frequent missing data due to equipment failures, power outages, and transmission interruptions. Existing imputation studies often evaluate methods on pre-cleaned datasets or report a single overall error, rather than evaluating performance across real-world gap lengths and station missingness levels.

## Data

Real hourly CPCB data (Kaggle `rohanrao/air-quality-data-in-india`, `station_hour.csv`). Main benchmark: **10 Delhi stations** spanning 1.29% to 55.27% PM2.5 missingness. Deep-dive case studies on 3 Delhi stations:

| Station | Missing PM2.5 | Missing % |
| ------- | ------------- | --------- |
| DL027   | 435           | 2.06%     |
| DL007   | 20,480        | 42.50%    |
| DL014   | 26,600        | 55.27%    |

Variables: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, AQI + temporal features (hour, month, dayofweek).

## Methods

Five imputation approaches evaluated on PM2.5:

1. **Mean imputation** (baseline)
2. **Forward-fill** (baseline)
3. **Linear interpolation** (time-local)
4. **KNN imputation** (k=5, multivariate)
5. **MICE-style iterative imputation** (`IterativeImputer`, max_iter=10, multivariate; single stochastic imputation)

Gap lengths: **Short (2h), Medium (12h), Long (48h)** inside observed blocks. Evaluation: MAE and RMSE (mean ± SD). Robustness: PM10 target, 4th station, real-gap adjacency around genuine CPCB missing blocks, 10-station benchmark, Wilcoxon signed-rank tests, and 5-seed MICE stability.

## Key Findings

- **Overall 10-station MAE:** Short → Linear wins (10.86); Medium → MICE wins (18.61); Long → MICE wins (21.07).
- **Wilcoxon tests (n=200 pairs each):**
  - Medium gaps: MICE vs Linear p = 1.4×10⁻¹⁵ (MICE better by 12.70 MAE).
  - Long gaps: MICE vs Linear p = 3.3×10⁻²⁷ (MICE better by 23.30 MAE).
  - Long gaps: MICE vs KNN p = 3.6×10⁻⁹.
  - Short gaps: MICE vs Linear p = 2.8×10⁻⁶ (Linear better); MICE vs KNN p = 0.88 (statistically tied).
- **Real-gap adjacency test:** MICE lowest MAE near genuine CPCB outages on all 3 stations (15.07, 31.82, 27.03).
- **MICE seed stability:** SD across 5 seeds is 2–5 MAE units, far smaller than method differences (12–23 MAE).

## Practical Recommendation

- Short gap + clean station → **Linear interpolation**
- Short gap + heavily missing station → **KNN or MICE**
- Any gap ≥12h → **MICE**

## Limitations & Future Work

- Only Delhi stations; generalisation to other Indian cities and pollutants needs testing.
- Single stochastic MICE (`IterativeImputer`), not full multiple imputation with Rubin's rules pooling.
- High variance across real gaps reflects heterogeneous sensor failure modes; MNAR-aware methods and seasonal stratification are future work.

## Reproducibility

- Python 3.14, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `scipy`.
- Scripts `step1`–`step9` run in order; full benchmark completes in under 2 minutes.
- Raw data excluded via `.gitignore`; download via `kagglehub.dataset_download("rohanrao/air-quality-data-in-india")`.

## License

MIT License for code.
