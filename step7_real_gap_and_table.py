import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# 1) Print FULL main PM2.5 table from Step A
res = pd.read_csv("full_robustness_results.csv")
main_pm25 = res[(res['Target'] == 'PM2.5') & (res['Station'].isin(['DL027', 'DL007', 'DL014']))]
pivot_mae = main_pm25.pivot_table(index=['Station', 'GapType'], columns='Method', values='MAE_mean').round(2)
pivot_mae = pivot_mae[['Mean', 'ForwardFill', 'Linear', 'KNN', 'MICE']]
print("=== MAIN PM2.5 MAE TABLE (5 methods) ===")
print(pivot_mae.to_string())
pivot_mae.to_csv("main_pm25_mae_table.csv")

# 2) REAL-GAP ADJACENCY TEST (fixed NaN handling)
df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)
real_gap_results = []

for sid in ['DL027', 'DL007', 'DL014']:
    s = df[df['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
    valid_cols = [c for c in all_pollutants if s[c].notnull().mean() >= 0.10]
    pm_idx = valid_cols.index('PM2.5')

    is_null = s['PM2.5'].isnull().values
    runs, start = [], None
    for i, val in enumerate(is_null):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= 2:
                runs.append((start, i))
            start = None

    # Require 2 observed hours before the gap AND at least 2 observed hours after
    usable = [r for r in runs if r[0] >= 2 and r[1] < len(s) - 2 and not s.loc[r[0]-2:r[0]-1, 'PM2.5'].isnull().any()]
    chosen = rng.choice(len(usable), size=min(20, len(usable)), replace=False) if usable else []

    errs = {m: [] for m in ['Linear', 'KNN', 'MICE']}

    for idx in chosen:
        g_start, g_end = usable[idx]
        mask_start, mask_end = g_start - 2, g_start

        win_start = max(0, mask_start - 72)
        win_end = min(len(s), g_end + 72)
        win = s.loc[win_start:win_end-1, valid_cols].reset_index(drop=True).copy()

        local_start = mask_start - win_start
        local_end = mask_end - win_start

        true_vals = win.loc[local_start:local_end-1, 'PM2.5'].values.copy()
        win.loc[local_start:local_end-1, 'PM2.5'] = np.nan

        pred_lin = win['PM2.5'].interpolate(method='linear', limit_direction='both').loc[local_start:local_end-1].values
        pred_knn = KNNImputer(n_neighbors=5).fit_transform(win)[local_start:local_end, pm_idx]
        pred_mice = IterativeImputer(max_iter=10, random_state=42).fit_transform(win)[local_start:local_end, pm_idx]

        for m, p in [('Linear', pred_lin), ('KNN', pred_knn), ('MICE', pred_mice)]:
            if np.isnan(p).any():
                continue
            mae = np.mean(np.abs(p - true_vals))
            rmse = np.sqrt(np.mean((p - true_vals) ** 2))
            errs[m].append((mae, rmse))

    for m, store in errs.items():
        if not store:
            continue
        maes = np.array([x[0] for x in store])
        rmses = np.array([x[1] for x in store])
        real_gap_results.append({
            'Station': sid, 'Method': m, 'N_valid_tests': len(store),
            'MAE_mean': round(maes.mean(), 2), 'MAE_sd': round(maes.std(), 2),
            'RMSE_mean': round(rmses.mean(), 2), 'RMSE_sd': round(rmses.std(), 2)
        })

real_df = pd.DataFrame(real_gap_results)
real_df.to_csv("real_gap_adjacency_results.csv", index=False)
print("\n=== REAL-GAP ADJACENCY TEST RESULTS ===")
print(real_df.to_string(index=False))