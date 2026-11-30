'''
Builds a dataset for the ML missing-data detector: ALL rows for a random subset of
stations (so each station's hourly timeline stays intact, unlike the random slices).
Reads the big file in chunks so it does not need much RAM.

Input:  data/processed/epa_2025_all.csv   (made by convert_epa.py)
Output: data/processed/epa_stations_subset.csv

Run from the project root: python src/make_station_subset.py [num_stations]
'''

import sys

import pandas as pd

IN_PATH = "data/processed/epa_2025_all.csv"
OUT_PATH = "data/processed/epa_stations_subset.csv"
SEED = 550
CHUNK = 1_000_000

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100

# Pass 1: collect the unique station ids (only one column is read).
stations = set()
for chunk in pd.read_csv(IN_PATH, usecols=["station_id"], dtype=str, chunksize=CHUNK):
    stations.update(chunk["station_id"].unique())

stations = sorted(stations)
chosen = set(pd.Series(stations).sample(n=min(n, len(stations)), random_state=SEED))
print(f"{len(stations):,} stations in total, keeping {len(chosen)}")

# Pass 2: stream the file and keep only rows from the chosen stations.
rows = 0
first = True
for chunk in pd.read_csv(IN_PATH, dtype=str, chunksize=CHUNK):
    keep = chunk[chunk["station_id"].isin(chosen)]
    keep.to_csv(OUT_PATH, mode="w" if first else "a", header=first, index=False)
    first = False
    rows += len(keep)

print(f"{len(chosen)} stations, {rows:,} rows -> {OUT_PATH}")