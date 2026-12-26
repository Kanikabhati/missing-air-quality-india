import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 220)

# ---------- PART 1: Wilcoxon signed-rank tests ----------
per_test = pd.read_csv("expanded_per_test_errors.csv")

sig_rows = []
for gap in ['Short', 'Medium', 'Long']:
    sub = per_test[per_test['GapType'] == gap]
    # Pair by (Station, TestIndex)
    piv = sub.pivot_table(index=['Station', 'TestIndex'], columns='Method', values='MAE')
    piv = piv.dropna()

    pairs = [('MICE', 'Linear'), ('MICE', 'KNN'), ('KNN', 'Linear')]
    for a, b in pairs:
        diff = piv[a] - piv[b]
        stat, p = wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
        sig_rows.append({
            'GapType': gap,
            'Comparison': f'{a} vs {b}',
            'N_pairs': len(diff),
            'Mean_diff_MAE': round(diff.mean(), 3),
            'Median_diff_MAE': round(diff.median(), 3),
            'Wilcoxon_stat': stat,
            'p_value': p,
            'Significant_0.05': p < 0.05
        })

sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv("wilcoxon_significance_tests.csv", index=False)
print("=== WILCOXON SIGNED-RANK TESTS (10 stations) ===")
print(sig_df.to_string(index=False))

# ---------- PART 2: 5-seed stability check for MICE ----------
df = pd.read_csv("three_stations_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df['hour'] = df['Datetime'].dt.hour
df['month'] = df['Datetime'].dt.month
df['dayofweek'] = df['Datetime'].dt.dayofweek

all_pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']
seeds = [1, 7, 42, 99, 2024]
rng = np.random.default_rng(123)

seed_rows = []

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
        chosen = rng.choice(len(blocks), size=min(10, len(blocks)), replace=False)
        for seed in seeds:
            errs = []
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

                pred = IterativeImputer(max_iter=10, random_state=seed).fit_transform(win)[local_g_start:local_g_end, pm_idx]
                if np.isnan(pred).any():
                    continue
                errs.append(np.mean(np.abs(pred - true_vals)))

            if errs:
                seed_rows.append({
                    'Station': sid, 'GapType': gap_type,
                    'Seed': seed, 'MAE_mean': round(np.mean(errs), 2)
                })

seed_df = pd.DataFrame(seed_rows)
seed_df.to_csv("mice_seed_stability.csv", index=False)
print("\n=== MICE 5-SEED STABILITY (std across seeds) ===")
stability = seed_df.groupby(['Station', 'GapType'])['MAE_mean'].agg(['mean', 'std']).round(2)
print(stability.to_string())