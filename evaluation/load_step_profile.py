'''
Times each step of load_batch() separately (same SQL as src/loader.py).

Run from the project root: python evaluation/load_step_profile.py
Output: results/load_step_profile.csv
'''

import contextlib
import csv
import io
import os
import sys
import time

from psycopg2 import sql

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ingest import extract_csv
from loader import create_table_if_not_exists, get_connection, META_COLS

DATA = "data/processed/epa_1m.csv"
BATCH_SIZES = [10_000, 50_000, 100_000]
TABLE = "bench_ingest"
STEPS = ["buffer", "temp_table", "copy", "insert", "commit"]
OUT_PATH = "results/load_step_profile.csv"


def drop_table(conn):
    with conn.cursor() as cur:
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(TABLE)))
    conn.commit()


def profile(conn, batch_size):
    drop_table(conn)
    times = dict.fromkeys(STEPS, 0.0)
    columns = None
    t_ident = sql.Identifier(TABLE)

    with contextlib.redirect_stdout(io.StringIO()):
        for batch in extract_csv(DATA, batch_size, []):
            if columns is None:
                columns = [k for k in batch[0] if k not in META_COLS]
                create_table_if_not_exists(conn, TABLE, columns)
            all_cols = columns + list(META_COLS)
            col_list = sql.SQL(", ").join(sql.Identifier(c) for c in all_cols)

            start = time.perf_counter()
            buf = io.StringIO()
            writer = csv.writer(buf)
            for rec in batch:
                writer.writerow([rec[c] for c in all_cols])
            buf.seek(0)
            times["buffer"] += time.perf_counter() - start

            with conn.cursor() as cur:
                start = time.perf_counter()
                cur.execute(sql.SQL("CREATE TEMP TABLE staging (LIKE {t} INCLUDING DEFAULTS) "
                                    "ON COMMIT DROP").format(t=t_ident))
                times["temp_table"] += time.perf_counter() - start

                start = time.perf_counter()
                cur.copy_expert(sql.SQL("COPY staging ({c}) FROM STDIN WITH (FORMAT csv)")
                                .format(c=col_list).as_string(conn), buf)
                times["copy"] += time.perf_counter() - start

                start = time.perf_counter()
                cur.execute(sql.SQL("INSERT INTO {t} ({c}) SELECT {c} FROM staging "
                                    "ON CONFLICT (source_file, source_line) DO NOTHING")
                            .format(t=t_ident, c=col_list))
                times["insert"] += time.perf_counter() - start

            start = time.perf_counter()
            conn.commit()
            times["commit"] += time.perf_counter() - start

    return {k: round(v, 3) for k, v in times.items()}


def main():
    conn = get_connection()
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch_size", *STEPS])
        writer.writeheader()
        for batch_size in BATCH_SIZES:
            times = profile(conn, batch_size)
            writer.writerow({"batch_size": batch_size, **times})
            print(f"batch {batch_size:>7,}: " + "  ".join(f"{k} {v:5.2f}s" for k, v in times.items()))
    drop_table(conn)
    conn.close()
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
