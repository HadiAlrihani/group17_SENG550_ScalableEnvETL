'''
Spark DataFrame version of quality_report.py, timed against the Python version.

Run from the project root (needs JAVA_HOME set to Java 17):
    python evaluation/spark_quality.py --verify     # Spark counts should equal Python counts
    python evaluation/spark_quality.py              # timing experiments
Output: results/spark_vs_python.csv, results/spark_cores.csv
'''

import argparse
import csv
import time

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from quality_report import ISSUES, RANGES, SENTINELS, UNITS, report as python_report

COLUMNS = ["station_id", "location", "timestamp", "parameter", "value", "unit"]
SCHEMA = StructType([StructField(c, StringType()) for c in COLUMNS]
                    + [StructField("_corrupt_record", StringType())])

SIZES = {
    "10k": "data/processed/epa_10k.csv",
    "100k": "data/processed/epa_100k.csv",
    "1m": "data/processed/epa_1m.csv",
    "5m": "data/processed/epa_5m.csv",
}
CORES = [1, 2, 4, 8]
SIZE_CORES = 8
RUNS = 3


def start_spark(cores):
    start = time.perf_counter()
    spark = (SparkSession.builder.master(f"local[{cores}]").appName("quality_report")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", str(cores * 4))
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             # UTC so the daylight saving hour isn't dropped (EPA times have no timezone)
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark, time.perf_counter() - start


def spark_report(spark, path):
    df =(spark.read.csv(path, header=True, schema=SCHEMA, mode="PERMISSIVE",
                         columnNameOfCorruptRecord="_corrupt_record")
          .withColumn("row_id", F.monotonically_increasing_id()))

    value = F.trim(F.col("value"))
    # try_cast because Spark 4's cast() raises on values like "abc"
    num = value.try_cast("double")
    lo = F.coalesce(*[F.when(F.col("parameter") == p, F.lit(r[0])) for p, r in RANGES.items()])
    hi = F.coalesce(*[F.when(F.col("parameter") == p, F.lit(r[1])) for p, r in RANGES.items()])
    unit = F.coalesce(*[F.when(F.col("parameter") == p, F.lit(u)) for p, u in UNITS.items()])

    df =df.withColumn("issue",
        F.when(F.col("_corrupt_record").isNotNull(), "bad_row")
         .when(~F.col("parameter").isin(list(RANGES)) | F.col("parameter").isNull(), "unknown_parameter")
         .when(value.isNull() | (value == ""), "blank")
         .when(num.isNull(), "non_numeric")
         .when(num.isin(list(SENTINELS)), "sentinel")
         .when((num < lo) | (num > hi), "out_of_range")
         .otherwise(""))

    # keep the first clean row per key, in file order
    first = Window.partitionBy("station_id", "timestamp", "parameter", F.col("issue") == "").orderBy("row_id")
    df = df.withColumn("dup_rank", F.row_number().over(first))
    ts = F.try_to_timestamp(F.col("timestamp"), F.lit("yyyy-MM-dd HH:mm"))
    df = (df.withColumn("issue",
              F.when((F.col("issue") == "") & (F.col("dup_rank") > 1), "duplicate")
               .when((F.col("issue") == "") & (F.col("unit") != unit), "unit_mismatch")
               .when((F.col("issue") == "") & ts.isNull(), "bad_timestamp")
               .otherwise(F.col("issue")))
            .withColumn("ts", ts)
            .cache())

    counts = {r["issue"]: r["count"] for r in df.groupBy("issue").count().collect()}
    rows = sum(counts.values())

    series = (df.where((F.col("issue") != "bad_row") & F.col("ts").isNotNull()
                       & F.col("parameter").isin(list(RANGES)))
                .groupBy("station_id", "parameter")
                .agg(F.min("ts").alias("first"), F.max("ts").alias("last"),
                     F.sum(F.when(F.col("issue") == "", 1).otherwise(0)).alias("clean"))
                .agg(F.count("*").alias("series"),
                     F.sum(F.floor((F.unix_timestamp("last") - F.unix_timestamp("first")) / 3600) + 1)
                      .alias("expected"),
                     F.sum("clean").alias("clean"))
                .collect()[0])
    df.unpersist()

    expected, clean = series["expected"] or 0, series["clean"] or 0
    result = {"rows": rows, **{i: counts.get(i, 0) for i in ISSUES}}
    result["flagged_rows"] = sum(result[i] for i in ISSUES)
    result["series"] = series["series"]
    result["expected_slots"] = expected
    result["missing_slots"] = max(expected - clean, 0)
    return result


def verify():
    spark, _ = start_spark(SIZE_CORES)
    files = ["test_stations.csv", "data/processed/epa_faulted.csv", SIZES["1m"]]
    keys = ["rows", *ISSUES, "flagged_rows", "series", "expected_slots", "missing_slots"]
    all_match = True
    for path in files:
        py, sp = python_report(path), spark_report(spark, path)
        diff = {k: (py[k], sp[k]) for k in keys if py[k] != sp[k]}
        all_match &= not diff
        print(f"{path}: {'MATCH' if not diff else 'MISMATCH ' + str(diff)}")
    spark.stop()
    print("All counts match." if all_match else "Counts differ, fix before timing.")


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result["rows"]


def experiments():
    with open("results/spark_vs_python.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "size", "run", "rows", "seconds", "rows_per_s", "startup_s"])

        for label, path in SIZES.items():
            for run in range(1, RUNS + 1):
                s, rows = timed(python_report, path)
                w.writerow(["python", label, run, rows, round(s, 3), round(rows / s), 0])
                print(f"python      {label:>5} run {run}: {s:6.2f}s")

        spark, startup = start_spark(SIZE_CORES)
        print(f"spark startup ({SIZE_CORES} cores): {startup:.2f}s")
        for label, path in SIZES.items():
            for run in range(1, RUNS + 1):
                s, rows = timed(spark_report, spark, path)
                w.writerow([f"spark_{SIZE_CORES}", label, run, rows, round(s, 3),
                            round(rows / s), round(startup, 3)])
                print(f"spark_{SIZE_CORES}     {label:>5} run {run}: {s:6.2f}s")
        spark.stop()

    with open("results/spark_cores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cores", "run", "seconds", "startup_s"])
        for cores in CORES:
            spark, startup = start_spark(cores)
            for run in range(1, RUNS + 1):
                s, _ = timed(spark_report, spark, SIZES["5m"])
                w.writerow([cores, run, round(s, 3), round(startup, 3)])
                print(f"5m on {cores} cores run {run}: {s:6.2f}s")
            spark.stop()

    print("Saved results/spark_vs_python.csv and results/spark_cores.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    verify() if args.verify else experiments()
