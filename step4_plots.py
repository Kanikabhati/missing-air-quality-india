import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

res = pd.read_csv("imputation_results.csv")

# 1) One plot: MAE by station and gap type, 3 methods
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
        vals = [sub[(sub['GapType'] == g) & (sub['Method'] == m)]['MAE_mean'].values[0] for g in gap_order]
        ax.bar(x + (i - 1) * width, vals, width, label=m, color=colors[m])
    ax.set_title(station)
    ax.set_xticks(x)
    ax.set_xticklabels(['Short (2h)', 'Medium (12h)', 'Long (48h)'])
    ax.set_xlabel('Gap Length')
    if station == 'DL027':
        ax.set_ylabel('Mean Absolute Error (MAE)')
    ax.grid(axis='y', alpha=0.3)

axes[0].legend()
plt.suptitle('PM2.5 Imputation Error by Station and Gap Length', fontsize=14)
plt.tight_layout()
plt.savefig('mae_comparison.png', dpi=300, bbox_inches='tight')
print("Saved mae_comparison.png")

# 2) Clean table to CSV for your thesis
pivot = res.pivot_table(index=['Station', 'GapType'], columns='Method', values='MAE_mean').round(2)
pivot.to_csv('mae_table_for_thesis.csv')
print(pivot)