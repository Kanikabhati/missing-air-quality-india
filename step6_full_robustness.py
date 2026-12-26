import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])

all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)

def run_experiment(target_col, stations, gap_lengths):
    results = []
    for sid in stations:
        s = df[df['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
        valid_cols = [c for c in all_pollutants if s[c].notnull().mean() >= 0.10]
        if target_col not in valid_cols:
            continue
        target_idx = valid_cols.index(target_col)

        obs = s[target_col].notnull().values
        blocks, start = [], None
        for i, val in enumerate(obs):
            if val and start is None:
                start = i
            elif not val and start is not None:
                blocks.append((start, i)); start = None
        if start is not None:
            blocks.append((start, len(obs)))
        blocks = [b for b in blocks if b[1] - b[0] >= 72]

        if len(blocks) == 0:
            continue

        for gap_type, gap_len in gap_lengths:
            chosen = rng.choice(len(blocks), size=min(20, len(blocks)), replace=False)
            errs = {m: [] for m in ['Mean', 'ForwardFill', 'Linear', 'KNN', 'MICE']}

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
                win = s.loc[win_start:win_end-1, valid_cols].reset_index(drop=True).copy()

                local_g_start = g_start - win_start
                local_g_end = local_g_start + gap_len

                true_vals = win.loc[local_g_start:local_g_end-1, target_col].values.copy()
                win.loc[local_g_start:local_g_end-1, target_col] = np.nan

                # 1) Mean baseline
                mean_val = np.nanmean(win[target_col].values)
                pred_mean = np.full(gap_len, mean_val)

                # 2) Forward-fill baseline
                pred_ffill = win[target_col].ffill().bfill().loc[local_g_start:local_g_end-1].values

                # 3) Linear
                pred_lin = win[target_col].interpolate(method='linear', limit_direction='both').loc[local_g_start:local_g_end-1].values

                # 4) KNN
                knn = KNNImputer(n_neighbors=5)
                knn_arr = knn.fit_transform(win)
                pred_knn = knn_arr[local_g_start:local_g_end, target_idx]

                # 5) MICE
                mice = IterativeImputer(max_iter=10, random_state=42)
                mice_arr = mice.fit_transform(win)
                pred_mice = mice_arr[local_g_start:local_g_end, target_idx]

                preds = {
                    'Mean': pred_mean,
                    'ForwardFill': pred_ffill,
                    'Linear': pred_lin,
                    'KNN': pred_knn,
                    'MICE': pred_mice
                }

                for m, p in preds.items():
                    mae = np.mean(np.abs(p - true_vals))
                    rmse = np.sqrt(np.mean((p - true_vals) ** 2))
                    errs[m].append((mae, rmse))

            for m, store in errs.items():
                if not store:
                    continue
                maes = np.array([x[0] for x in store])
                rmses = np.array([x[1] for x in store])
                results.append({
                    'Target': target_col,
                    'Station': sid,
                    'GapType': gap_type,
                    'GapLength_hours': gap_len,
                    'Method': m,
                    'N_tests': len(store),
                    'MAE_mean': round(maes.mean(), 2),
                    'MAE_sd': round(maes.std(), 2),
                    'RMSE_mean': round(rmses.mean(), 2),
                    'RMSE_sd': round(rmses.std(), 2)
                })
    return pd.DataFrame(results)

# --- MAIN EXPERIMENT: PM2.5 across 3 stations ---
stations = ['DL027', 'DL007', 'DL014']
gap_lengths = [('Short', 2), ('Medium', 12), ('Long', 48)]
res_pm25 = run_experiment('PM2.5', stations, gap_lengths)

# --- ROBUSTNESS: PM10 across same 3 stations ---
res_pm10 = run_experiment('PM10', stations, gap_lengths)

# --- ROBUSTNESS: 4th station (DL013) for PM2.5 ---
res_station4 = run_experiment('PM2.5', ['DL013'], gap_lengths)

all_res = pd.concat([res_pm25, res_pm10, res_station4], ignore_index=True)
all_res.to_csv("full_robustness_results.csv", index=False)

print("Saved full_robustness_results.csv with", len(all_res), "rows.")
print("\n=== PM2.5 Main Results (MAE Mean ± SD) ===")
print(res_pm25[['Station', 'GapType', 'Method', 'MAE_mean', 'MAE_sd', 'RMSE_mean', 'RMSE_sd']])