import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

res = pd.read_csv("imputation_results.csv")

# 1) RMSE comparison plot
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
gap_order = ['Short', 'Medium', 'Long']
stations = ['DL027', 'DL007', 'DL014']
methods = ['Linear', 'KNN', 'MICE']
colors = {'Linear': '#4C72B0', 'KNN': '#DD8452', 'MICE': '#55A868'}

for ax, station in zip(axes, stations):
    sub = res[res['Station'] == station]
    x = np.arange(len(gap_order))
    width = 0.25
    for i, m in enumerate(methods):
        vals = [sub[(sub['GapType'] == g) & (sub['Method'] == m)]['RMSE_mean'].values[0] for g in gap_order]
        ax.bar(x + (i - 1) * width, vals, width, label=m, color=colors[m])
    ax.set_title(station)
    ax.set_xticks(x)
    ax.set_xticklabels(['Short (2h)', 'Medium (12h)', 'Long (48h)'])
    ax.set_xlabel('Gap Length')
    if station == 'DL027':
        ax.set_ylabel('RMSE')
    ax.grid(axis='y', alpha=0.3)

axes[0].legend()
plt.suptitle('PM2.5 Imputation RMSE by Station and Gap Length', fontsize=14)
plt.tight_layout()
plt.savefig('rmse_comparison.png', dpi=300, bbox_inches='tight')
print("Saved rmse_comparison.png")

# 2) Summary table of real missingness patterns for the 3 stations
df = pd.read_csv("three_stations_hourly.csv")
rows = []
for sid in stations:
    s = df[df['StationId'] == sid]
    total = len(s)
    miss = s['PM2.5'].isnull().sum()
    rows.append({
        'Station': sid,
        'Total_hours': total,
        'Missing_PM25': miss,
        'Missing_pct': round(miss / total * 100, 2),
        'Start': s['Datetime'].min(),
        'End': s['Datetime'].max()
    })
summary_df = pd.DataFrame(rows)
summary_df.to_csv("station_missingness_summary.csv", index=False)
print("\nStation missingness summary:")
print(summary_df)