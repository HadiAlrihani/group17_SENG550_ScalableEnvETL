'''
A full ETL pipeline for ingesting air/weather CSV data at scale.
'''

'''
The extract portion of the ETL. Ingests the dataset CSV's and yield's batches
to the next phase of the pipeline. It also handles structural errors such as records
that are missing values or are not parsable. 
'''

import csv


def extract_csv(file_path, batch_size, rejects):
    lines_read = 0
    rows_yielded = 0

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)

        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError(f"The file {file_path} is empty.")

        headers = [h.strip().lower() for h in headers]
        batch = []

        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as e:
                rejects.append((reader.line_num, None, str(e)))
                continue

            lines_read += 1

            if not row:
                continue


            if len(row) != len(headers): # missing values
                rejects.append((reader.line_num, row, "Wrong field count."))
                continue

            # map headers to rows
            record = dict(zip(headers, row))
            record["source file"] = file_path
            record["source line"] = reader.line_num
            batch.append(record)

            if len(batch) == batch_size: # yield filled batch
                rows_yielded += batch_size
                yield batch
                batch = []

        if batch: # yield all non-empty batches
            rows_yielded += len(batch)
            yield batch

    print(f"{lines_read} lines read, {rows_yielded} rows yielded, {len(rejects)} rejected.")


def ETL():
    rejects = []
    for batch in extract_csv("test_stations.csv", 3, rejects):
        pass #temporary

if __name__ == "__main__":
    ETL()