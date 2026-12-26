# Missing Air Quality Data in India: Gap-Length Stratified Imputation

## Problem

India's CPCB air quality monitoring network suffers from frequent missing data due to equipment failures, power outages, and transmission interruptions. Existing imputation studies often evaluate methods on pre-cleaned datasets or report a single overall error, rather than evaluating performance across real-world gap lengths.

## Data

Real hourly CPCB data from three Delhi stations with sharply different missingness levels (Kaggle `rohanrao/air-quality-data-in-india`, `station_hour.csv`):

| Station | Total hours | Missing PM2.5 | Missing % |
| ------- | ----------- | ------------- | --------- |
| DL027   | 21,134      | 435           | 2.06%     |
| DL007   | 48,192      | 20,480        | 42.50%    |
| DL014   | 48,128      | 26,600        | 55.27%    |

Variables: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, AQI.

## Methods

Five imputation approaches evaluated on PM2.5:

1. **Mean imputation** (baseline)
2. **Forward-fill** (baseline)
3. **Linear interpolation** (time-local)
4. **KNN imputation** (k=5, multivariate)
5. **MICE / IterativeImputer** (iterative regression, multivariate)

Gap lengths tested: **Short (2h), Medium (12h), Long (48h)** inside observed blocks (20 random tests per cell), evaluated by **MAE and RMSE (mean ± SD)**. Robustness: repeated on **PM10** and a fourth station (**DL013**), plus a **real-gap adjacency test** around genuine CPCB missing blocks.

## Key Findings

- **Mean and Forward-fill are unreliable everywhere** (MAE 26–61).
- **Medium (12h) and Long (48h) gaps:** **MICE wins on all three stations** (MAE 13.5–23.2), beating Linear by up to 3×.
- **Short (2h) gaps:** **Linear wins on clean/medium stations** (DL027: 13.50; DL007: 27.27), but **KNN/MICE beat Linear on the heavily missing station DL014** (9.39/9.69 vs 14.93).
- **Real-gap adjacency test confirms the same ranking**: MICE has the lowest MAE near genuine CPCB outages on all three stations (15.07, 31.82, 27.03).

### Main Results Table (MAE)

| Station | Gap    | Mean  | ForwardFill | Linear | KNN   | MICE  |
| ------- | ------ | ----- | ----------- | ------ | ----- | ----- |
| DL027   | Short  | 36.67 | 26.08       | 13.50  | 21.70 | 17.14 |
| DL027   | Medium | 49.41 | 42.30       | 30.37  | 26.63 | 15.14 |
| DL027   | Long   | 34.00 | 52.85       | 36.31  | 18.58 | 14.79 |
| DL007   | Short  | 38.79 | 26.35       | 27.27  | 32.03 | 28.53 |
| DL007   | Medium | 42.54 | 37.64       | 27.18  | 18.79 | 18.53 |
| DL007   | Long   | 42.95 | 60.83       | 47.39  | 34.76 | 23.20 |
| DL014   | Short  | 46.54 | 25.08       | 14.93  | 9.39  | 9.69  |
| DL014   | Medium | 42.73 | 53.06       | 37.92  | 15.66 | 13.52 |
| DL014   | Long   | 34.72 | 48.74       | 44.37  | 17.70 | 14.29 |

## Practical Recommendation

- Short gap + clean station → **Linear interpolation**
- Short gap + heavily missing station → **KNN or MICE**
- Any gap ≥12h → **MICE**

## Limitations & Future Work

- Only three Delhi stations; generalisation to other cities and pollutants needs testing.
- High variance across real gaps (SD up to 116) reflects heterogeneous sensor failure modes; MNAR-aware methods should be explored.
- Future work: seasonal stratification, probabilistic imputation with uncertainty intervals, and benchmarking against deep-learning imputation.

## Reproducibility

- Python 3.14, `pandas`, `numpy`, `scikit-learn`, `matplotlib`.
- Scripts run in order: `step1` → `step7`; full experiment completes in under 1 minute.
- Raw data (`station_hour.csv`, `three_stations_hourly.csv`) excluded via `.gitignore`; download via `kagglehub.dataset_download("rohanrao/air-quality-data-in-india")`.

## License

MIT License for code.
