'''
Row-level validation for the ETL. Works on one batch at a time, so it can run
between extract and load.

Checks (first failing check wins): missing key field, bad timestamp, blank value,
non-numeric value, sentinel (-999 / -9999), out-of-range value (temp in C).

Duplicates across batches, spikes, and missing hours need more than one batch of
context, so they are handled after loading (see detect_missing.py).

Use in ETL.py:

    from validate import validate_batch, write_rejects
    ...
    for batch in extract_csv(file_path, batch_size, rejects):
        if not table_ready:
            columns = [k for k in batch[0] if k not in META_COLS]
            create_table_if_not_exists(connection, table, columns)
            table_ready = True

        good, bad = validate_batch(batch)
        write_rejects(bad)
        if good:
            inserted = load_batch(connection, table, columns, good)
'''

import csv
import math
import os
from datetime import datetime

REJECTS_PATH = "data/processed/rejects.csv"
TS_FORMAT = "%Y-%m-%d %H:%M"
REQUIRED = ("station_id", "timestamp", "parameter")
SENTINELS = (-999.0, -9999.0)
RANGES = {"temp": (-60, 60), "humidity": (0, 105), "pm2.5": (-20, 1000)}  # temp in C


def check_record(rec):
    """Returns the reason a record is invalid, or None if it passes."""
    for col in REQUIRED:
        if not (rec.get(col) or "").strip():
            return f"missing_{col}"

    try:
        datetime.strptime(rec["timestamp"].strip(), TS_FORMAT)
    except ValueError:
        return "bad_timestamp"

    raw = (rec.get("value") or "").strip()
    if raw == "":
        return "blank"
    try:
        v = float(raw)
    except ValueError:
        return "non_numeric"
    if not math.isfinite(v):
        return "non_numeric"
    if v in SENTINELS:
        return "sentinel"

    limits = RANGES.get(rec["parameter"].strip().lower())
    if limits and not (limits[0] <= v <= limits[1]):
        return "out_of_range"
    return None


def validate_batch(batch):
    """Splits a batch (list of record dicts) into (good, rejected).
    rejected is a list of (record, reason)."""
    good, rejected = [], []
    for rec in batch:
        reason = check_record(rec)
        if reason is None:
            good.append(rec)
        else:
            rejected.append((rec, reason))
    return good, rejected


def write_rejects(rejected, path=REJECTS_PATH):
    """Appends rejected records to a csv so rejected rows can be counted and inspected."""
    if not rejected:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["source_file", "source_line", "reason",
                        "station_id", "timestamp", "parameter", "value"])
        for rec, reason in rejected:
            w.writerow([rec.get("source_file"), rec.get("source_line"), reason,
                        rec.get("station_id"), rec.get("timestamp"),
                        rec.get("parameter"), rec.get("value")])


if __name__ == "__main__":
    # Standalone check, no database needed:
    #   python src/validate.py data/processed/epa_faulted.csv
    import collections
    import sys
    import time

    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/epa_faulted.csv"
    t0 = time.perf_counter()
    total = good_n = 0
    reasons = collections.Counter()

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        batch = []
        for rec in reader:
            batch.append(rec)
            if len(batch) == 50000:
                good, bad = validate_batch(batch)
                total += len(batch)
                good_n += len(good)
                reasons.update(reason for _, reason in bad)
                batch = []
        if batch:
            good, bad = validate_batch(batch)
            total += len(batch)
            good_n += len(good)
            reasons.update(reason for _, reason in bad)

    elapsed = time.perf_counter() - t0
    print(f"{total:,} rows checked, {good_n:,} passed, {total - good_n:,} rejected")
    for reason, n in sorted(reasons.items()):
        print(f"  {reason}: {n:,}")
    print(f"{elapsed:.1f}s ({total / elapsed:,.0f} rows/sec)")