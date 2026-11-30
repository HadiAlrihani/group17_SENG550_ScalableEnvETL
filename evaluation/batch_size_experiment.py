'''
Batch size experiment: same data (1M slice), different batch sizes.

Shows how batching affects throughput and memory. Reuses run_once from benchmark.py.

Run from the project root: python evaluation/batch_size_experiment.py
Output: results/batch_size.csv
'''

import csv
import os

from benchmark import run_once, reset_table, get_connection, SLICES, RUNS

DATA = SLICES["1m"]
BATCH_SIZES = [100, 1_000, 5_000, 10_000, 50_000, 100_000]
OUT_PATH = "results/batch_size.csv"


def main():
    os.makedirs("results", exist_ok=True)
    conn = get_connection()
    fields = ["batch_size", "run", "rows", "rejected", "extract_s", "load_s",
              "total_s", "rows_per_s", "peak_rss_mb", "table_mb"]

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for batch_size in BATCH_SIZES:
            for run in range(1, RUNS + 1):
                result = run_once(conn, DATA, batch_size)
                writer.writerow({"batch_size": batch_size, "run": run, **result})
                f.flush()
                print(f"batch {batch_size:>7,} run {run}: total {result['total_s']:>6.2f}s  "
                      f"{result['rows_per_s']:>8,} rows/s  peak {result['peak_rss_mb']} MB")

    reset_table(conn)
    conn.close()
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
