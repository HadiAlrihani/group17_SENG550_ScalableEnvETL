# Scalable Environmental ETL with Data Quality Monitoring

SENG 550 Group 17, Topic 8: Automated Data Quality Monitoring for Large-Scale Environmental Datasets.

A batch ETL pipeline that streams hourly air quality and weather readings (PM2.5, temperature,
humidity) from CSV into PostgreSQL, validates every record, fills missing measurements, and is
evaluated for scalability and data quality.

## Project layout

```
src/
  ingest.py                 Extract: streams the CSV in batches (generator)
  validate.py               Transform: per-record validation rules
  modify_missing.py         Transform: missing value recovery (forward fill, running mean, group mean)
  loader.py                 Load: COPY into a staging table, then INSERT ... ON CONFLICT DO NOTHING
  ETL.py                    The full pipeline: extract -> validate -> forward fill -> load
  convert_epa.py            Converts the raw EPA files to the project format and makes size slices
  make_station_subset.py    All rows for N random stations (keeps hourly timelines intact)
  inject_and_validate.py    Plants known faults and scores the validation against them
  detect_missing.py         ML detection of missing hourly slots vs a rule baseline
  detect_outliers.py        ML outlier detection (Isolation Forest) vs a rule baseline
  export_missing.py         Writes every missing hourly slot out for imputation
evaluation/
  benchmark.py              Extract / transform / load time, throughput, memory, table size per data size
  batch_size_experiment.py  Loader throughput and memory vs batch size
  temp_buffers_check.py     Tests whether Postgres temp_buffers explains slow large batches
  load_step_profile.py      Times each step inside load_batch
  quality_report.py         Counts quality issues and missing hourly slots in any CSV
  spark_quality.py          Same quality report in Spark, checked against Python and timed
  pipeline_stages.py        Times the cleaning stages with a quality report before and after
  plots.py                  Makes the figures in results/figures/
results/                    CSV results and figures
```

Data format used by every script: `station_id, location, timestamp, parameter, value, unit`
(timestamp `YYYY-MM-DD HH:MM`, temperature in °C).

## Setup

Requires Python 3.9+, PostgreSQL, and Java 17 (only for the Spark script).

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
createdb air_quality
```

Create a `.env` file in the project root:

```
PGHOST=localhost
PGPORT=5432
PGDB=air_quality
PGUSER=<your postgres user>
PGPASSWORD=<your password, or leave blank>
```

## Data

Source: US EPA AirData pre-generated hourly files for 2025, from
https://aqs.epa.gov/aqsweb/airdata/download_files.html (PM2.5 FRM/FEM `88101`, `TEMP`, `RH_DP`).
Download and unzip them into `data/raw/`:

```
data/raw/hourly_88101_2025.csv
data/raw/hourly_TEMP_2025.csv
data/raw/hourly_RH_DP_2025.csv
```

Then build the processed files (all commands run from the project root):

```
python src/convert_epa.py                          # epa_2025_all.csv (18.6M rows) + 10k/100k/1m/5m slices
python src/make_station_subset.py 100              # epa_stations_subset.csv (100 stations)
python src/inject_and_validate.py data/processed/epa_stations_subset.csv   # epa_faulted.csv + fault_log.csv
```

`test_stations.csv` is a small sample in the same format for quick tests.

## Running the ETL

```
python src/ETL.py <csv file> <table name> <batch size>
python src/ETL.py data/processed/epa_faulted.csv demo_table 10000
```

Rejected records and the reason for each are appended to `data/processed/rejects.csv`
(delete it between runs to get fresh counts).

## Missing data and outliers

```
python src/detect_missing.py data/processed/epa_stations_subset.csv
python src/detect_outliers.py data/processed/epa_stations_subset.csv
python src/export_missing.py data/processed/epa_2025_all.csv
python src/modify_missing.py          # combines the data with the missing slots and forward fills them
```

## Evaluation

```
python evaluation/benchmark.py
python evaluation/batch_size_experiment.py
python evaluation/temp_buffers_check.py
python evaluation/load_step_profile.py
python evaluation/quality_report.py data/processed/epa_faulted.csv --label faulted
python evaluation/pipeline_stages.py data/processed/epa_faulted.csv --label faulted_100st
python evaluation/spark_quality.py --verify       # Spark counts should equal Python counts
python evaluation/spark_quality.py                # Spark vs Python timing
python evaluation/plots.py
```

The Spark script needs `JAVA_HOME` pointing to Java 17, for example
`export JAVA_HOME=/opt/homebrew/opt/openjdk@17` on macOS with Homebrew.
