'''
A full ETL pipeline for ingesting air/weather CSV data at scale.
'''

from ingest import extract_csv
from loader import create_table_if_not_exists, load_batch, get_connection, META_COLS
from validate import check_record, write_rejects
from modify_missing import forward_fill, is_missing
import time
import sys


def ETL(connection, file_path, table, batch_size):
    rejects = []
    rows_extracted = 0
    rows_inserted = 0
    rows_rejected = 0
    rows_recovered = 0
    rows_unresolved = 0

    last_values = {}
    table_ready = False

    pipeline_start = time.perf_counter()

    batches = iter(extract_csv(file_path, batch_size, rejects))

    while True:
        start = time.perf_counter()

        try:
            batch = next(batches)
        except StopIteration:
            break

        end = time.perf_counter()

        print(f"Elapsed EXTRACT time: {end - start:.6f} seconds")

        rows_extracted += len(batch)

        start = time.perf_counter()

        # TRANSFORM: Validation
        good_batch = []
        bad_batch = []

        for record in batch:
            reason = check_record(record)

            if reason is None or reason == "blank":
                good_batch.append(record)
            else:
                bad_batch.append((record, reason))

        write_rejects(bad_batch)

        rows_rejected += len(bad_batch)

        if not good_batch:
            continue

        # TRANSFORM: Missing value recovery
        good_batch, recovered_count = forward_fill(
            good_batch, last_values
        )

        rows_recovered += recovered_count

        # Separate unresolved measurements
        loadable_batch = []
        unresolved_batch = []

        for record in good_batch:
            if is_missing(record["value"]):
                rows_unresolved += 1
                unresolved_batch.append((record, "unresolved_missing"))
            else:
                loadable_batch.append(record)

        write_rejects(unresolved_batch)

        end = time.perf_counter()

        print(f"Elapsed TRANSFORM time: {end - start:.6f} seconds")
        print(f"Recovered in batch: {recovered_count}")

        if not loadable_batch:
            continue

        # LOAD
        start = time.perf_counter()

        if not table_ready:
            columns = [
                k for k in loadable_batch[0]
                if k not in META_COLS
            ]

            create_table_if_not_exists(
                connection, table, columns
            )

            table_ready = True

        inserted = load_batch(
            connection, table, columns, loadable_batch
        )

        rows_inserted += inserted

        end = time.perf_counter()

        print(f"Elapsed LOAD time: {end - start:.6f} seconds\n")

    elapsed = time.perf_counter() - pipeline_start

    print("\nETL Results")
    print("Rows extracted:", rows_extracted)
    print("Rows rejected by validation:", rows_rejected)
    print("Rows recovered:", rows_recovered)
    print("Rows unresolved:", rows_unresolved)
    print("Rows inserted:", rows_inserted)
    print("Extraction rejects:", len(rejects))
    print(f"Total execution time: {elapsed:.4f} seconds")
    print(f"Throughput: {rows_extracted / elapsed:,.2f} records/sec")


if __name__ == "__main__":
    file_path = (
        sys.argv[1] if len(sys.argv) > 1
        else "data/processed/epa_combined_full.csv"
    )

    table = (
        sys.argv[2] if len(sys.argv) > 2
        else "environmental_data"
    )

    batch_size = (
        int(sys.argv[3]) if len(sys.argv) > 3
        else 40000
    )

    connection = get_connection()

    try:
        ETL(connection, file_path, table, batch_size)
    finally:
        connection.close()