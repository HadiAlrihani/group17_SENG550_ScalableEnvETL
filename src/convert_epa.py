'''
Converts the raw EPA AirData hourly files into the test_stations.csv format
(station_id, location, timestamp, parameter, value, unit) and writes size slices.

Input:  data/raw/hourly_88101_2025.csv, hourly_TEMP_2025.csv, hourly_RH_DP_2025.csv
Output: data/processed/epa_2025_all.csv, epa_10k.csv, epa_100k.csv, epa_1m.csv, epa_5m.csv

Run from the project root: python src/convert_epa.py
'''

import csv
import os
import random
import time

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
INPUT_FILES = ["hourly_88101_2025.csv", "hourly_TEMP_2025.csv", "hourly_RH_DP_2025.csv"]
OUT_HEADER = ["station_id", "location", "timestamp", "parameter", "value", "unit"]

# Only these EPA parameter codes are kept (drops dew point, which is mixed into the RH_DP file).
KEEP = {
    "88101": ("pm2.5", "ug/m3"),
    "62101": ("temp", "C"),
    "62201": ("humidity", "%"),
}

SLICE_SIZES = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000, "5m": 5_000_000}
SEED = 550


def fahrenheit_to_celsius(value):
    try:
        return f"{(float(value) - 32) * 5 / 9:.1f}"
    except ValueError:
        return None


def convert_row(row):
    code = row["Parameter Code"].strip()
    if code not in KEEP:
        return None

    parameter, unit = KEEP[code]
    value = row["Sample Measurement"].strip()

    if parameter == "temp":
        celsius = fahrenheit_to_celsius(value)
        if celsius is None:
            # Left as-is on purpose so validation catches it.
            unit = row["Units of Measure"].strip()
        else:
            value = celsius

    # POC is included because one site can have several instruments for the same
    # parameter; without it their readings would look like duplicates.
    station_id = "-".join([
        row["State Code"].strip(), row["County Code"].strip(),
        row["Site Num"].strip(), row["POC"].strip(),
    ])
    location = f'{row["County Name"].strip()}, {row["State Name"].strip()}'
    timestamp = f'{row["Date Local"].strip()} {row["Time Local"].strip()}'

    return [station_id, location, timestamp, parameter, value, unit]


def convert_all(full_path):
    total = 0
    with open(full_path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(OUT_HEADER)

        for name in INPUT_FILES:
            kept = skipped = 0
            with open(os.path.join(RAW_DIR, name), newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    converted = convert_row(row)
                    if converted is None:
                        skipped += 1
                        continue
                    writer.writerow(converted)
                    kept += 1
            print(f"  {name}: kept {kept:,}, skipped {skipped:,}")
            total += kept
    return total


def write_slices(full_path, total):
    # Random sampling, not the first N rows, since the raw files are sorted by state.
    # Slices are nested (10k is inside 100k, etc.) and sizes are approximate.
    rng = random.Random(SEED)
    files, writers, counts = {}, {}, {}

    for label in SLICE_SIZES:
        files[label] = open(os.path.join(OUT_DIR, f"epa_{label}.csv"), "w", newline="", encoding="utf-8")
        writers[label] = csv.writer(files[label])
        writers[label].writerow(OUT_HEADER)
        counts[label] = 0

    with open(full_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            u = rng.random()
            for label, size in SLICE_SIZES.items():
                if u < size / total:
                    writers[label].writerow(row)
                    counts[label] += 1

    for label in SLICE_SIZES:
        files[label].close()
        print(f"  epa_{label}.csv: {counts[label]:,} rows")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    full_path = os.path.join(OUT_DIR, "epa_2025_all.csv")
    start = time.perf_counter()

    print("Pass 1: converting raw EPA files")
    total = convert_all(full_path)
    print(f"  total rows in {full_path}: {total:,}")

    print("Pass 2: writing size slices")
    write_slices(full_path, total)

    print(f"Done in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
