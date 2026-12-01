'''
A full ETL pipeline for ingesting air/weather CSV data at scale.
'''

from ingest import extract_csv
from loader import create_table_if_not_exists, load_batch, get_connection, META_COLS
from validate import validate_batch, write_rejects   
from modify_missing import group_mean, collect_statistics
import time

def ETL(connection, file_path, table, batch_size):
    rejects = []
    rows_extracted = 0
    rows_inserted = 0
    rows_rejected = 0        
    stats = {}            
    table_ready = False

    for batch in extract_csv(file_path, batch_size, rejects):
        #start = time.perf_counter()
        rows_extracted += len(batch)

        start = time.perf_counter()
        #TRANSFORM
        good_batch, bad_batch = validate_batch(batch)             
        write_rejects(bad_batch)                            
        rows_rejected += len(bad_batch)                     
        if not good_batch:                                  
            continue                                  

        collect_statistics(good_batch, stats)
        good_batch, _ = group_mean(good_batch, stats)
        
        end = time.perf_counter()
        print(f"Elapsed TRANSFORM time: {end - start:.6f} seconds")

        start = time.perf_counter()
        if not table_ready:
            columns = [k for k in batch[0] if k not in META_COLS]
            create_table_if_not_exists(connection, table, columns)
            table_ready = True

        inserted = load_batch(connection, table, columns, good_batch)
        rows_inserted += inserted
        end = time.perf_counter()

        print(f"Elapsed LOAD time: {end - start:.6f} seconds\n")
    print(f"{rows_extracted} rows extracted, {rows_rejected} rejected by validation, {rows_inserted} rows inserted")

if __name__ == "__main__":
    connection = get_connection()
    table = "timed_table"
    ETL(connection, "data/processed/epa_1m.csv", table, 40000)