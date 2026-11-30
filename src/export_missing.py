'''
Exports every missing hourly slot in the standard format
(station_id, location, timestamp, parameter, value, unit) with value left blank,
so the imputation step can fill the blanks in.

A slot is missing if its (station, parameter, hour) has no valid reading: the row is
absent, or its value is blank, non-numeric, or a sentinel (-999 / -9999).

Input:  a converted EPA csv, e.g. data/processed/epa_stations_subset.csv
Output: data/processed/epa_missing_slots.csv

Run from the project root:
    python src/export_missing.py data/processed/epa_stations_subset.csv
'''

import sys
import time

import numpy as np
import pandas as pd

OUT_PATH = "data/processed/epa_missing_slots.csv"
OUT_HEADER = ["station_id", "location", "timestamp", "parameter", "value", "unit"]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/epa_stations_subset.csv"
    t0 = time.perf_counter()

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["num"] = pd.to_numeric(df["value"], errors="coerce")
    df.loc[df["num"].isin([-999, -9999]), "num"] = np.nan
    df = df.dropna(subset=["ts"])

    parts = []
    for (station, param), g in df.groupby(["station_id", "parameter"]):
        valid = pd.DatetimeIndex(g.loc[g["num"].notna(), "ts"].unique())
        full = pd.date_range(g["ts"].min(), g["ts"].max(), freq="h")
        gaps = full.difference(valid)
        if len(gaps) == 0:
            continue
        parts.append(pd.DataFrame({
            "station_id": station,
            "location": g["location"].iloc[0],
            "timestamp": gaps.strftime("%Y-%m-%d %H:%M"),
            "parameter": param,
            "value": "",
            "unit": g["unit"].iloc[0],
        }))

    out = pd.concat(parts) if parts else pd.DataFrame(columns=OUT_HEADER)
    out = out[OUT_HEADER].sort_values(["station_id", "parameter", "timestamp"])
    out.to_csv(OUT_PATH, index=False)

    print(f"{len(df):,} rows read, {len(out):,} missing slots -> {OUT_PATH} "
          f"({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()