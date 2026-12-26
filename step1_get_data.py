import pandas as pd

df = pd.read_csv("station_hour.csv", low_memory=False)

print("Total rows:", len(df))
print("Number of stations:", df['StationId'].nunique())

# Check overall missing values
print("\nTotal missing values per column:")
print(df.isnull().sum())

# Check missing rate for PM2.5 by station (top 10 most complete and 10 messiest)
pm_missing = df.groupby('StationId')['PM2.5'].apply(lambda x: x.isnull().mean() * 100)
print("\n10 Cleanest stations (% missing PM2.5):")
print(pm_missing.sort_values().head(10))

print("\n10 Messiest stations (% missing PM2.5):")
print(pm_missing.sort_values(ascending=False).head(10))

import pandas as pd

df = pd.read_csv("station_hour.csv", low_memory=False)
df['Datetime'] = pd.to_datetime(df['Datetime'])

# Calculate PM2.5 missing % and date range for each station
summary = df.groupby('StationId').agg(
    total_rows=('PM2.5', 'size'),
    pm25_missing_pct=('PM2.5', lambda x: x.isnull().mean() * 100),
    start_date=('Datetime', 'min'),
    end_date=('Datetime', 'max')
).reset_index()

# Filter stations that have >10000 rows and missing between 2% and 60%
good = summary[(summary['total_rows'] > 10000) & 
               (summary['pm25_missing_pct'] >= 2) & 
               (summary['pm25_missing_pct'] <= 60)].sort_values('pm25_missing_pct')

print("Number of usable stations:", len(good))
print("\nLow missing (~2-10%):")
print(good.head(5))

print("\nMedium missing (~15-30%):")
print(good[(good['pm25_missing_pct'] > 15) & (good['pm25_missing_pct'] < 35)].head(5))

print("\nHigh missing (~35-60%):")
print(good[(good['pm25_missing_pct'] > 35) & (good['pm25_missing_pct'] <= 60)].head(5))

import pandas as pd

df = pd.read_csv("station_hour.csv", low_memory=False)
df['Datetime'] = pd.to_datetime(df['Datetime'])

target_stations = ['DL027', 'DL013', 'DL007', 'DL014', 'DL008']
sub = df[df['StationId'].isin(target_stations)]

for sid in target_stations:
    s = sub[sub['StationId'] == sid].sort_values('Datetime')
    total = len(s)
    miss = s['PM2.5'].isnull().sum()
    miss_pct = miss / total * 100
    # Count consecutive NaN runs (gap lengths in hours)
    is_null = s['PM2.5'].isnull()
    groups = (is_null != is_null.shift()).cumsum()
    runs = s[is_null].groupby(groups).size()
    
    print(f"\nStation {sid}: rows={total}, missing={miss} ({miss_pct:.2f}%)")
    print(f"  Start: {s['Datetime'].min()} | End: {s['Datetime'].max()}")
    print(f"  Number of gaps: {len(runs)}")
    print(f"  Short gaps (1-2h): {(runs <= 2).sum()}, Medium (3-24h): {((runs > 2) & (runs <= 24)).sum()}, Long (>24h): {(runs > 24).sum()}")