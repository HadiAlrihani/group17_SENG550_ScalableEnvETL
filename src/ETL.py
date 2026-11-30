'''
A full ETL pipeline for ingesting air/weather CSV data at scale.
'''

from ingest import extract_csv
from loader import create_table_if_not_exists, load_batch, get_connection, META_COLS
import time

def ETL(connection, file_path, table, batch_size):
    rejects = []
    rows_extracted = 0
    rows_inserted = 0
    table_ready = False

    for batch in extract_csv(file_path, batch_size, rejects):
        #start = time.perf_counter()
        if not table_ready:
            columns = [k for k in batch[0] if k not in META_COLS]
            create_table_if_not_exists(connection, table, columns)
            table_ready = True

        inserted = load_batch(connection, table, columns, batch)
        rows_extracted += len(batch)
        rows_inserted += inserted
        #end = time.perf_counter()

        #print(f"Elapsed LOAD time: {end - start:.6f} seconds")
    print(f"{rows_extracted} rows extracted, {rows_inserted} rows inserted")

if __name__ == "__main__":
    connection = get_connection()
    table = "timed_table"
    ETL(connection, "data/hourly_RH_DP_2025.csv", table, 40000)