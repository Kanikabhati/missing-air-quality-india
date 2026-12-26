
# Missing Air Quality Data in India: Gap-Length Stratified Imputation

## Problem

India's CPCB air quality monitoring network suffers from frequent missing data due to equipment failures, power outages, and transmission issues. Standard imputation methods are often tested on clean data — not on real station-level gaps.

## Data

Real hourly CPCB data from 3 Delhi stations with different missingness levels (from Kaggle `rohanrao/air-quality-data-in-india`, `station_hour.csv`):

- **DL027** — 2.06% missing (clean)
- **DL007** — 42.50% missing (medium)
- **DL014** — 55.27% missing (high)

Total: 117,454 hourly rows, 10 pollutant variables.

## Methods

Evaluated 3 imputation methods on PM2.5:

1. **Linear interpolation** (time-local baseline)
2. **KNN imputation** (multivariate, k=5)
3. **MICE / IterativeImputer** (multivariate iterative regression)

Evaluation: simulated gaps of **2h, 12h, and 48h** inside observed blocks; measured MAE and RMSE against true held-out values.

## Key Findings

- **Short gaps (2h):** Linear interpolation is best on clean stations; KNN/MICE are better when station missingness is high.
- **Medium gaps (12h):** MICE wins on all three stations (MAE 13.5–18.5 vs Linear 27.2–37.9).
- **Long gaps (48h):** MICE wins consistently; Linear error is 2–3× higher.
- **Practical guide:** Use Linear for short gaps on clean data; use MICE for any gap ≥12h or on high-missingness stations.



### Key Result Table (Mean Absolute Error)

| Station | Missing % | Short (2h)               | Medium (12h) | Long (48h)   |
| ------- | --------- | ------------------------ | ------------ | ------------ |
| DL027   | 2.06%     | Linear (13.50)           | MICE (15.14) | MICE (14.79) |
| DL007   | 42.50%    | Linear (27.27)           | MICE (18.53) | MICE (23.20) |
| DL014   | 55.27%    | KNN (9.39) / MICE (9.69) | MICE (13.52) | MICE (14.29) |

## Files

- `step1_get_data.py` — download and inspect dataset
- `step2_prepare_stations.py` — build hourly grids for 3 stations
- `step3_impute_compare.py` — run gap-stratified imputation comparison
- `step4_plots.py` — generate MAE comparison chart
- `imputation_results.csv` — full results (MAE, RMSE, std)
- `mae_table_for_thesis.csv` — pivot table for paper
- `mae_comparison.png` — figure

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python step1_get_data.py
python step2_prepare_stations.py
python step3_impute_compare.py
python step4_plots.py
```
