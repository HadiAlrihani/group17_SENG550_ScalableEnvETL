'''
Checks whether raising temp_buffers speeds up large batches.

Run from the project root: python evaluation/temp_buffers_check.py
Output: results/temp_buffers.csv
'''

import csv

from benchmark import run_once, reset_table, get_connection, SLICES, RUNS

DATA = SLICES["1m"]
BATCH_SIZES = [10_000, 50_000, 100_000]
SETTINGS = ["8MB", "256MB"]
OUT_PATH = "results/temp_buffers.csv"


def main():
    fields = ["temp_buffers", "batch_size", "run", "total_s", "load_s", "rows_per_s"]

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for setting in SETTINGS:
            # temp_buffers can only be set before the session uses a temp table
            conn = get_connection()
            with conn.cursor() as cur:
                cur.execute(f"SET temp_buffers = '{setting}'")
                cur.execute("SHOW temp_buffers")
                actual = cur.fetchone()[0]
            conn.commit()

            for batch_size in BATCH_SIZES:
                for run in range(1, RUNS + 1):
                    r = run_once(conn, DATA, batch_size)
                    writer.writerow({"temp_buffers": actual, "batch_size": batch_size, "run": run,
                                     "total_s": r["total_s"], "load_s": r["load_s"],
                                     "rows_per_s": r["rows_per_s"]})
                    f.flush()
                    print(f"temp_buffers {actual:>6}  batch {batch_size:>7,} run {run}: "
                          f"load {r['load_s']:>5.2f}s  {r['rows_per_s']:>8,} rows/s")

            reset_table(conn)
            conn.close()

    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
