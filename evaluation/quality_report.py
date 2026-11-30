'''
Data quality report for any CSV in the standard format
(station_id, location, timestamp, parameter, value, unit).

Run it on the data before and after each pipeline step to measure the improvement.
Rules and their order match Hasan's validate() in src/inject_and_validate.py,
plus unit and timestamp checks. Each row gets at most one issue.

Run from the project root:
    python evaluation/quality_report.py data/processed/epa_1m.csv --label raw_1m
Output: printed summary, plus one row appended to results/quality_report.csv
'''

import argparse
import csv
import os
import time
from datetime import datetime

RANGES = {"temp": (-60, 60), "humidity": (0, 105), "pm2.5": (-20, 1000)}
UNITS = {"temp": "C", "humidity": "%", "pm2.5": "ug/m3"}
SENTINELS = {-999.0, -9999.0}
ISSUES = ["bad_row", "blank", "non_numeric", "sentinel", "out_of_range", "duplicate",
          "unit_mismatch", "bad_timestamp", "unknown_parameter"]
OUT_PATH = "results/quality_report.csv"


def classify(row, seen_keys):
    '''Returns the issue for one row, or "" if it's clean.'''
    # DictReader fills missing columns with None and puts extra columns under the key None.
    if None in row or None in row.values():
        return "bad_row"

    param, value = row["parameter"], row["value"].strip()

    if param not in RANGES:
        return "unknown_parameter"
    if value == "":
        return "blank"
    try:
        num = float(value)
    except ValueError:
        return "non_numeric"
    if num in SENTINELS:
        return "sentinel"
    lo, hi = RANGES[param]
    if not lo <= num <= hi:
        return "out_of_range"

    # Hashing the key keeps memory manageable on millions of rows.
    key = hash((row["station_id"], row["timestamp"], param))
    if key in seen_keys:
        return "duplicate"
    seen_keys.add(key)

    if row["unit"] != UNITS[param]:
        return "unit_mismatch"
    return ""


def report(path):
    counts = dict.fromkeys(ISSUES, 0)
    seen_keys = set()
    groups = {}  # (station, parameter) -> [first hour, last hour, clean readings]
    rows = 0

    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows += 1
            issue = classify(row, seen_keys)
            if issue == "bad_row":
                counts[issue] += 1
                continue

            try:
                ts = datetime.fromisoformat(row["timestamp"])
            except ValueError:
                issue = issue or "bad_timestamp"
                ts = None

            if issue:
                counts[issue] += 1
            if ts is None or row["parameter"] not in RANGES:
                continue

            g = groups.setdefault((row["station_id"], row["parameter"]), [ts, ts, 0])
            g[0], g[1] = min(g[0], ts), max(g[1], ts)
            if not issue:
                g[2] += 1

    # Missing slots: hours between a series' first and last reading that have no clean reading.
    # Only meaningful when each station's timeline is complete (not on the random slices).
    expected = sum(int((last - first).total_seconds() // 3600) + 1 for first, last, _ in groups.values())
    clean = sum(g[2] for g in groups.values())

    flagged = sum(counts.values())
    return {
        "rows": rows,
        **counts,
        "flagged_rows": flagged,
        "flagged_pct": round(100 * flagged / rows, 3) if rows else 0.0,
        "series": len(groups),
        "expected_slots": expected,
        "missing_slots": max(expected - clean, 0),
        "missing_slot_pct": round(100 * (expected - clean) / expected, 3) if expected else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    start = time.perf_counter()
    result = report(args.path)
    elapsed = time.perf_counter() - start

    print(f"{args.path} ({result['rows']:,} rows, {elapsed:.1f}s)")
    for issue in ISSUES:
        print(f"  {issue:18s} {result[issue]:>10,}")
    print(f"  {'flagged rows':18s} {result['flagged_rows']:>10,}  ({result['flagged_pct']}%)")
    print(f"  {'missing slots':18s} {result['missing_slots']:>10,}  "
          f"({result['missing_slot_pct']}% of {result['expected_slots']:,} expected hourly slots)")

    os.makedirs("results", exist_ok=True)
    new_file = not os.path.exists(OUT_PATH)
    with open(OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "file", "seconds", *result])
        if new_file:
            writer.writeheader()
        writer.writerow({"label": args.label, "file": args.path, "seconds": round(elapsed, 2), **result})


if __name__ == "__main__":
    main()
