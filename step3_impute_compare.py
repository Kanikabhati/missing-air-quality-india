import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])

all_pollutants = ['PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)
results = []

for sid in ['DL027', 'DL007', 'DL014']:
    s = df[df['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
    valid_cols = ['PM2.5'] + [c for c in all_pollutants if s[c].notnull().mean() >= 0.10]
    print(f"\n=== {sid} | features: {valid_cols} ===")

    obs = s['PM2.5'].notnull().values
    blocks, start = [], None
    for i, val in enumerate(obs):
        if val and start is None:
            start = i
        elif not val and start is not None:
            blocks.append((start, i)); start = None
    if start is not None:
        blocks.append((start, len(obs)))
    blocks = [b for b in blocks if b[1] - b[0] >= 72]
    print(f"{sid}: {len(blocks)} usable blocks")

    pm_col = valid_cols.index('PM2.5')

    for gap_type, gap_len in [('Short', 2), ('Medium', 12), ('Long', 48)]:
        chosen = rng.choice(len(blocks), size=min(20, len(blocks)), replace=False)
        err_linear, err_knn, err_mice = [], [], []

        for idx in chosen:
            b_start, b_end = blocks[idx]
            max_offset = (b_end - b_start) - gap_len
            if max_offset < 0:
                continue
            offset = rng.integers(0, max_offset + 1)
            g_start = b_start + offset
            g_end = g_start + gap_len

            win_start = max(0, g_start - 72)
            win_end = min(len(s), g_end + 72)

            # Slice and reset index to 0..N-1
            win = s.loc[win_start:win_end-1, valid_cols].reset_index(drop=True).copy()
            local_g_start = g_start - win_start
            local_g_end = local_g_start + gap_len  # exclusive

            true_vals = win.loc[local_g_start:local_g_end-1, 'PM2.5'].values.copy()
            win.loc[local_g_start:local_g_end-1, 'PM2.5'] = np.nan

            # 1) Linear
            lin_pred = win['PM2.5'].interpolate(method='linear', limit_direction='both').loc[local_g_start:local_g_end-1].values

            # 2) KNN
            knn = KNNImputer(n_neighbors=5)
            knn_arr = knn.fit_transform(win)
            knn_pred = knn_arr[local_g_start:local_g_end, pm_col]

            # 3) MICE
            mice = IterativeImputer(max_iter=10, random_state=42)
            mice_arr = mice.fit_transform(win)
            mice_pred = mice_arr[local_g_start:local_g_end, pm_col]

            for pred, store in [(lin_pred, err_linear), (knn_pred, err_knn), (mice_pred, err_mice)]:
                mae = np.mean(np.abs(pred - true_vals))
                rmse = np.sqrt(np.mean((pred - true_vals) ** 2))
                store.append((mae, rmse))

        for method, store in [('Linear', err_linear), ('KNN', err_knn), ('MICE', err_mice)]:
            if not store:
                continue
            maes = [x[0] for x in store]
            rmses = [x[1] for x in store]
            results.append({
                'Station': sid, 'GapType': gap_type, 'GapLength_hours': gap_len,
                'Method': method, 'N_tests': len(store),
                'MAE_mean': round(np.mean(maes), 2),
                'RMSE_mean': round(np.mean(rmses), 2),
                'RMSE_std': round(np.std(rmses), 2)
            })
            print(f"  {sid} | {gap_type} ({gap_len}h) | {method}: MAE={np.mean(maes):.2f}, RMSE={np.mean(rmses):.2f}")

res_df = pd.DataFrame(results)
res_df.to_csv("imputation_results.csv", index=False)
print("\nSaved imputation_results.csv with", len(res_df), "rows.")