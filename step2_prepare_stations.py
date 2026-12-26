import pandas as pd
import numpy as np

df = pd.read_csv("station_hour.csv", low_memory=False)
df['Datetime'] = pd.to_datetime(df['Datetime'])

stations = ['DL027', 'DL007', 'DL014']
cols = ['Datetime', 'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'AQI']

clean_frames = []

for sid in stations:
    s = df[df['StationId'] == sid].sort_values('Datetime')[cols].copy()
    # Build a complete hourly grid from start to end
    full_index = pd.date_range(start=s['Datetime'].min(), end=s['Datetime'].max(), freq='h')
    s = s.set_index('Datetime').reindex(full_index)
    s['StationId'] = sid
    s = s.reset_index().rename(columns={'index': 'Datetime'})
    clean_frames.append(s)
    print(sid, "grid rows:", len(s), "real PM2.5 missing %:", round(s['PM2.5'].isnull().mean()*100, 2))

out = pd.concat(clean_frames, ignore_index=True)
out.to_csv("three_stations_hourly.csv", index=False)
print("\nSaved three_stations_hourly.csv, total rows:", len(out))