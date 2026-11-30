'''
Scalability benchmark for the extract + load pipeline.

Runs the team's extract_csv and load_batch on each data slice, timing the two
stages separately, and records throughput, peak memory and table size.

Run from the project root: python evaluation/benchmark.py
Output: results/benchmark_scalability.csv
'''

import contextlib
import csv
import io
import os
import sys
import time

import psutil
from psycopg2 import sql

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ingest import extract_csv
from loader import create_table_if_not_exists, load_batch, get_connection, META_COLS

SLICES = {
    "10k": "data/processed/epa_10k.csv",
    "100k": "data/processed/epa_100k.csv",
    "1m": "data/processed/epa_1m.csv",
    "5m": "data/processed/epa_5m.csv",
}
BATCH_SIZE = 10_000
RUNS = 3
TABLE = "bench_ingest"
OUT_PATH = "results/benchmark_scalability.csv"


def reset_table(conn):
    with conn.cursor() as cur:
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(TABLE)))
    conn.commit()


def table_size_mb(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT pg_total_relation_size(%s)", (TABLE,))
        return cur.fetchone()[0] / 1024 / 1024


def run_once(conn, file_path, batch_size=BATCH_SIZE):
    '''One full extract + load of a file. Returns a dict of measurements.'''
    reset_table(conn)
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    rejects = []
    extract_s = load_s = 0.0
    rows = 0
    columns = None

    # extract_csv is a generator, so its time is spent inside next().
    # Timing next() and load_batch() separately splits the cost by stage.
    batches = extract_csv(file_path, batch_size, rejects)
    with contextlib.redirect_stdout(io.StringIO()):  # silence extract_csv's summary print
        while True:
            t0 = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                extract_s += time.perf_counter() - t0
                break
            extract_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if columns is None:
                columns = [k for k in batch[0] if k not in META_COLS]
                create_table_if_not_exists(conn, TABLE, columns)
            load_batch(conn, TABLE, columns, batch)
            load_s += time.perf_counter() - t0

            rows += len(batch)
            peak_rss = max(peak_rss, process.memory_info().rss)

    total_s = extract_s + load_s
    return {
        "rows": rows,
        "rejected": len(rejects),
        "extract_s": round(extract_s, 3),
        "load_s": round(load_s, 3),
        "total_s": round(total_s, 3),
        "rows_per_s": round(rows / total_s),
        "peak_rss_mb": round(peak_rss / 1024 / 1024, 1),
        "table_mb": round(table_size_mb(conn), 1),
    }


def main():
    os.makedirs("results", exist_ok=True)
    conn = get_connection()
    fields = ["slice", "run", "batch_size", "rows", "rejected", "extract_s", "load_s",
              "total_s", "rows_per_s", "peak_rss_mb", "table_mb"]

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for label, path in SLICES.items():
            for run in range(1, RUNS + 1):
                result = run_once(conn, path)
                writer.writerow({"slice": label, "run": run, "batch_size": BATCH_SIZE, **result})
                f.flush()
                print(f"{label:>5} run {run}: {result['rows']:>9,} rows  "
                      f"extract {result['extract_s']:>7.2f}s  load {result['load_s']:>7.2f}s  "
                      f"{result['rows_per_s']:>8,} rows/s  peak {result['peak_rss_mb']} MB  "
                      f"table {result['table_mb']} MB")

    reset_table(conn)
    conn.close()
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
