"""The loader portion of the ETL."""

import os
import csv
import io
from psycopg2 import sql, connect 
from dotenv import load_dotenv
import time

META_COLS = ("source_file", "source_line")

load_dotenv()


def get_connection():
    return connect(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDB", "postgres"),
        user=os.getenv("PGUSER", "postgres"),
        password = os.getenv("PGPASSWORD", "")
    )


"""Create the raw table if it doesn't exist.
CSV columns are stored as TEXT; metadata columns are added at the end."""
def create_table_if_not_exists(conn, table, columns):
    col_definitions = [sql.SQL("{} TEXT").format(sql.Identifier(c)) for c in columns]

    query = sql.SQL(
        "CREATE TABLE IF NOT EXISTS {t} ("
        "{cols},"
        "source_file TEXT NOT NULL, "
        "source_line INTEGER NOT NULL, "
        "ingested_at TIMESTAMPTZ DEFAULT now(), "
        "UNIQUE (source_file, source_line)"
        ")"
    ).format(
        t=sql.Identifier(table),
        cols=sql.SQL(", ").join(col_definitions),
    )

    with conn.cursor() as cur:
        cur.execute(query)
    conn.commit()


"""COPY one batch into a temp staging table, then insert only new rows.
Returns the number of rows actually inserted (duplicates are skipped)."""
def load_batch(conn, table, columns, batch):
    all_cols = list(columns) + list(META_COLS)

    # Turn the batch into an in-memory CSV buffer.
    # Empty strings are written unquoted, which COPY reads as NULL.
    buf = io.StringIO()
    writer = csv.writer(buf)
    #start = time.perf_counter()
    for rec in batch:
        writer.writerow([rec[c] for c in all_cols])
    #end = time.perf_counter()
    #print(f"Elapsed BATCH WRITE time: {end - start:.6f} seconds")
    buf.seek(0)

    col_list = sql.SQL(", ").join(sql.Identifier(c) for c in all_cols)

    try:
        with conn.cursor() as cur:
            # Temp staging table with the same columns, dropped at commit.
            cur.execute(
                sql.SQL(
                    "CREATE TEMP TABLE staging (LIKE {t} INCLUDING DEFAULTS) "
                    "ON COMMIT DROP"
                ).format(t=sql.Identifier(table))
            )
            #start = time.perf_counter()
            # Bulk copy the buffer into staging.
            cur.copy_expert(
                sql.SQL("COPY staging ({c}) FROM STDIN WITH (FORMAT csv)")
                .format(c=col_list)
                .as_string(conn),
                buf,
            )
            #end = time.perf_counter()
            #print(f"Elapsed BULK COPY time: {end - start:.6f} seconds")
            # Move only new rows into the real table.
            #start = time.perf_counter()
            cur.execute(
                sql.SQL(
                    "INSERT INTO {t} ({c}) SELECT {c} FROM staging "
                    "ON CONFLICT (source_file, source_line) DO NOTHING"
                ).format(t=sql.Identifier(table), c=col_list)
            )
            #end = time.perf_counter()
            #print(f"Elapsed REAL TABLE INSERTS time: {end - start:.6f} seconds \n")
            inserted = cur.rowcount

        conn.commit()  # also drops the staging table
        return inserted

    except Exception:
        conn.rollback()  # leave the connection usable, then let the error surface
        raise