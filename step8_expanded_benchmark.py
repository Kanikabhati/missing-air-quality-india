import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 220)

df = pd.read_csv("station_hour.csv", low_memory=False)
df['Datetime'] = pd.to_datetime(df['Datetime'])

# Add temporal features
df['hour'] = df['Datetime'].dt.hour
df['month'] = df['Datetime'].dt.month
df['dayofweek'] = df['Datetime'].dt.dayofweek

# Pick 10 Delhi (DL) stations that have usable PM2.5 (not 100% missing) and >= 15000 rows
dl_summary = df[df['StationId'].str.startswith('DL')].groupby('StationId').agg(
    rows=('PM2.5', 'size'),
    miss_pct=('PM2.5', lambda x: x.isnull().mean() * 100)
).reset_index()
dl_usable = dl_summary[(dl_summary['rows'] >= 15000) & (dl_summary['miss_pct'] < 90)].sort_values('miss_pct')

# Take 10 stations spanning low to high missingness
if len(dl_usable) >= 10:
    idx = np.linspace(0, len(dl_usable) - 1, 10).astype(int)
    stations = dl_usable.iloc[idx]['StationId'].tolist()
else:
    stations = dl_usable['StationId'].tolist()

print("Selected 10 stations:", stations)
print(dl_usable[dl_usable['StationId'].isin(stations)][['StationId', 'miss_pct']].to_string(index=False))

all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)

gap_lengths = [('Short', 2), ('Medium', 12), ('Long', 48)]
per_test_rows = []
summary_rows = []

for sid in stations:
    s = df[df['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
    valid_poll = [c for c in all_pollutants if s[c].notnull().mean() >= 0.10]
    valid_cols = valid_poll + ['hour', 'month', 'dayofweek']
    pm_idx = valid_cols.index('PM2.5')

    # Build complete hourly grid for this station
    full_idx = pd.date_range(start=s['Datetime'].min(), end=s['Datetime'].max(), freq='h')
    s = s.set_index('Datetime').reindex(full_idx).reset_index().rename(columns={'index': 'Datetime'})
    s['hour'] = s['Datetime'].dt.hour
    s['month'] = s['Datetime'].dt.month
    s['dayofweek'] = s['Datetime'].dt.dayofweek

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

    for gap_type, gap_len in gap_lengths:
        chosen = rng.choice(len(blocks), size=min(20, len(blocks)), replace=False)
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

            true_vals = win.loc[local_g_start:local_g_end-1, 'PM2.5'].values.copy()
            win.loc[local_g_start:local_g_end-1, 'PM2.5'] = np.nan

            pred_lin = win['PM2.5'].interpolate(method='linear', limit_direction='both').loc[local_g_start:local_g_end-1].values
            pred_knn = KNNImputer(n_neighbors=5).fit_transform(win)[local_g_start:local_g_end, pm_idx]
            pred_mice = IterativeImputer(max_iter=10, random_state=42).fit_transform(win)[local_g_start:local_g_end, pm_idx]

            for m, p in [('Linear', pred_lin), ('KNN', pred_knn), ('MICE', pred_mice)]:
                if np.isnan(p).any():
                    continue
                mae = np.mean(np.abs(p - true_vals))
                rmse = np.sqrt(np.mean((p - true_vals) ** 2))
                errs[m].append((mae, rmse))
                per_test_rows.append({
                    'Station': sid, 'GapType': gap_type, 'GapLength_hours': gap_len,
                    'Method': m, 'TestIndex': len(errs[m]), 'MAE': mae, 'RMSE': rmse
                })

        for m, store in errs.items():
            if not store:
                continue
            maes = np.array([x[0] for x in store])
            rmses = np.array([x[1] for x in store])
            summary_rows.append({
                'Station': sid, 'GapType': gap_type, 'GapLength_hours': gap_len,
                'Method': m, 'N_tests': len(store),
                'MAE_mean': round(maes.mean(), 2), 'MAE_sd': round(maes.std(), 2),
                'RMSE_mean': round(rmses.mean(), 2), 'RMSE_sd': round(rmses.std(), 2)
            })

per_test_df = pd.DataFrame(per_test_rows)
summary_df = pd.DataFrame(summary_rows)
per_test_df.to_csv("expanded_per_test_errors.csv", index=False)
summary_df.to_csv("expanded_10station_summary.csv", index=False)

print("\nSaved expanded_per_test_errors.csv:", len(per_test_df), "rows")
print("Saved expanded_10station_summary.csv:", len(summary_df), "rows")
print("\nOverall MAE by method and gap type (averaged over 10 stations):")
overall = summary_df.groupby(['GapType', 'Method'])['MAE_mean'].mean().unstack().round(2)
print(overall[['Linear', 'KNN', 'MICE']])