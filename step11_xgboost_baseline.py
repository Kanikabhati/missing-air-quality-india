import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from xgboost import XGBRegressor

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 220)

df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df['hour'] = df['Datetime'].dt.hour
df['month'] = df['Datetime'].dt.month
df['dayofweek'] = df['Datetime'].dt.dayofweek

all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
rng = np.random.default_rng(42)

results = []

for sid in ['DL027', 'DL007', 'DL014']:
    s = df[df['StationId'] == sid].sort_values('Datetime').reset_index(drop=True)
    valid_poll = [c for c in all_pollutants if s[c].notnull().mean() >= 0.10]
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
        chosen = rng.choice(len(blocks), size=min(20, len(blocks)), replace=False)
        errs = {m: [] for m in ['Linear', 'KNN', 'MICE', 'XGBoost']}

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

            # Linear
            pred_lin = win['PM2.5'].interpolate(method='linear', limit_direction='both').loc[local_g_start:local_g_end-1].values

            # KNN
            pred_knn = KNNImputer(n_neighbors=5).fit_transform(win)[local_g_start:local_g_end, pm_idx]

            # MICE (Ridge default)
            pred_mice = IterativeImputer(max_iter=10, random_state=42).fit_transform(win)[local_g_start:local_g_end, pm_idx]

            # XGBoost iterative imputer (only on target column using other columns; train on observed rows in window)
            train_df = win.dropna(subset=['PM2.5']).copy()
            test_df = win.loc[local_g_start:local_g_end-1, valid_cols].copy()

            if len(train_df) < 20:
                continue

            X_train = train_df.drop(columns=['PM2.5'])
            y_train = train_df['PM2.5']
            X_test = test_df.drop(columns=['PM2.5'])

            # Simple median fill for predictor NaNs just for XGBoost baseline
            med = X_train.median(numeric_only=True)
            X_train = X_train.fillna(med)
            X_test = X_test.fillna(med)

            xgb = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, n_jobs=-1)
            xgb.fit(X_train, y_train)
            pred_xgb = xgb.predict(X_test)

            for m, p in [('Linear', pred_lin), ('KNN', pred_knn), ('MICE', pred_mice), ('XGBoost', pred_xgb)]:
                if np.isnan(p).any():
                    continue
                errs[m].append(np.mean(np.abs(p - true_vals)))

        for m, store in errs.items():
            if store:
                results.append({
                    'Station': sid, 'GapType': gap_type,
                    'Method': m, 'N_tests': len(store),
                    'MAE_mean': round(np.mean(store), 2)
                })

res_df = pd.DataFrame(results)
res_df.to_csv("xgboost_comparison_results.csv", index=False)

print("=== XGBOOST vs CLASSICAL METHODS (MAE) ===")
print(res_df.pivot_table(index=['Station', 'GapType'], columns='Method', values='MAE_mean').round(2).to_string())