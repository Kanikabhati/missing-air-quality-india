import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 220)

df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df['month'] = df['Datetime'].dt.month
df['hour'] = df['Datetime'].dt.hour
df['dayofweek'] = df['Datetime'].dt.dayofweek

all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)

def run_subset(df_sub, label, mnar=False):
    rows = []
    for sid in ['DL027', 'DL007', 'DL014']:
        s = df_sub[df_sub['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
        if len(s) < 500:
            continue
        valid_poll = [c for c in all_pollutants if c in s.columns and s[c].notnull().mean() >= 0.10]
        valid_cols = valid_poll + ['hour', 'month', 'dayofweek']
        pm_idx = valid_cols.index('PM2.5')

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
        if len(blocks) == 0:
            continue

        for gap_type, gap_len in [('Short', 2), ('Medium', 12), ('Long', 48)]:
            chosen = rng.choice(len(blocks), size=min(15, len(blocks)), replace=False)
            errs = {m: [] for m in ['Linear', 'KNN', 'MICE']}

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

                # For MNAR: only keep this test if the gap values are high-pollution (top 25%)
                if mnar:
                    q75 = np.nanpercentile(win['PM2.5'].values, 75)
                    if np.nanmean(win.loc[local_g_start:local_g_end-1, 'PM2.5'].values) < q75:
                        continue

                true_vals = win.loc[local_g_start:local_g_end-1, 'PM2.5'].values.copy()
                win.loc[local_g_start:local_g_end-1, 'PM2.5'] = np.nan

                pred_lin = win['PM2.5'].interpolate(method='linear', limit_direction='both').loc[local_g_start:local_g_end-1].values
                pred_knn = KNNImputer(n_neighbors=5).fit_transform(win)[local_g_start:local_g_end, pm_idx]
                pred_mice = IterativeImputer(max_iter=10, random_state=42).fit_transform(win)[local_g_start:local_g_end, pm_idx]

                for m, p in [('Linear', pred_lin), ('KNN', pred_knn), ('MICE', pred_mice)]:
                    if np.isnan(p).any():
                        continue
                    errs[m].append(np.mean(np.abs(p - true_vals)))

            for m, store in errs.items():
                if store:
                    rows.append({
                        'Subset': label, 'Station': sid, 'GapType': gap_type,
                        'Method': m, 'N_tests': len(store), 'MAE_mean': round(np.mean(store), 2)
                    })
    return pd.DataFrame(rows)

# 1) Seasonal split
winter = df[df['month'].isin([11, 12, 1, 2])].copy()
non_winter = df[~df['month'].isin([11, 12, 1, 2])].copy()

res_season = pd.concat([
    run_subset(winter, 'Winter (Nov-Feb)', mnar=False),
    run_subset(non_winter, 'Non-Winter (Mar-Oct)', mnar=False)
], ignore_index=True)

res_season.to_csv("seasonal_stratification_results.csv", index=False)
print("=== SEASONAL STRATIFICATION (MAE) ===")
print(res_season.pivot_table(index=['Subset', 'GapType'], columns='Method', values='MAE_mean').round(2).to_string())

# 2) MNAR stress test on full data
res_mnar = run_subset(df, 'MNAR_Peak_Only', mnar=True)
res_mnar.to_csv("mnar_stress_results.csv", index=False)
print("\n=== MNAR STRESS TEST (deleting only high-pollution peaks) ===")
print(res_mnar.pivot_table(index=['GapType'], columns='Method', values='MAE_mean').round(2).to_string())