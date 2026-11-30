import math
from copy import deepcopy
import random
import time
from ingest import extract_csv
import tracemalloc
import pandas as pd
import csv

"""
Handles missing environmental measurements using
recovery techniques while supporting batch processing.

Recovery methods:
    1. Running Mean
    2. Forward Fill
    3. Two-Pass Group Mean

To generate the recovered dataset, run the following
commands from the project root:

    python src/convert_epa.py
    python src/export_missing.py data/processed/epa_2025_all.csv
    python src/modify_missing.py

Input:
    data/processed/epa_2025_all.csv
    data/processed/epa_missing_slots.csv

Output:
    data/processed/epa_combined_full.csv
    data/processed/epa_recovered_full.csv

Forward fill is the default recovery method based on
experimental accuracy and performance results.
"""

def is_missing(value):
    """
    Checks whether a measurement value is missing.
    """
    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() in ("", "null", "nan", "none", "na")

    return False

def get_group_key(record):
    """
    Groups related measurements by station, parameter, and unit.
    """
    return (
        record["station_id"],
        record["parameter"],
        record["unit"]
    )

def running_mean(batch, stats):
    """
    Replaces missing measurements using the mean of
    previously observed measurements in the same group.
    """
    imputed_count = 0

    for record in batch:
        key = get_group_key(record)
        value = record["value"]

        # Initialize statistics for a new group
        if key not in stats:
            stats[key] = {"sum": 0.0, "count": 0}

        # Replace missing measurements
        if is_missing(value):
            if stats[key]["count"] > 0:
                mean = stats[key]["sum"] / stats[key]["count"]
                record["value"] = str(mean)
                imputed_count += 1

        # Update statistics using observed measurements
        else:
            try:
                numeric_value = float(value)

                if math.isfinite(numeric_value):
                    stats[key]["sum"] += numeric_value
                    stats[key]["count"] += 1

            except (ValueError, TypeError):
                continue

    return batch, imputed_count

def forward_fill(batch, last_values):
    """
    Replaces missing measurements using the most recent
    observed measurement in the same group.
    """
    imputed_count = 0

    for record in batch:
        key = get_group_key(record)
        value = record["value"]

        # Replace missing measurements
        if is_missing(value):
            if key in last_values:
                record["value"] = last_values[key]
                imputed_count += 1

        # Store the most recent observed measurement
        else:
            try:
                numeric_value = float(value)

                if math.isfinite(numeric_value):
                    last_values[key] = value

            except (ValueError, TypeError):
                continue

    return batch, imputed_count

def collect_statistics(batch, stats):
    """
    Collects the sum and count of observed measurements
    for each group.
    """
    for record in batch:
        key = get_group_key(record)
        value = record["value"]

        if is_missing(value):
            continue

        try:
            numeric_value = float(value)

            if math.isfinite(numeric_value):
                if key not in stats:
                    stats[key] = {"sum": 0.0, "count": 0}

                stats[key]["sum"] += numeric_value
                stats[key]["count"] += 1

        except (ValueError, TypeError):
            continue

    return stats

def group_mean(batch, stats):
    """
    Replaces missing measurements using previously
    calculated group statistics.
    """
    imputed_count = 0

    for record in batch:
        key = get_group_key(record)
        value = record["value"]

        if is_missing(value):
            if key in stats and stats[key]["count"] > 0:
                mean = stats[key]["sum"] / stats[key]["count"]
                record["value"] = str(mean)
                imputed_count += 1

    return batch, imputed_count

def inject_missing(batch, rng, missing_rate=0.1):
    """Randomly removes measurements and stores their original values."""

    ground_truth = {}

    for i, record in enumerate(batch):
        value = record["value"]

        if is_missing(value):
            continue

        try:
            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                continue

        except (ValueError, TypeError):
            continue

        if rng.random() < missing_rate:
            ground_truth[i] = numeric_value
            record["value"] = ""

    return batch, ground_truth

def evaluate_recovery(batch, ground_truth):
    """Evaluates the accuracy of recovered measurements."""

    results = {}

    for index, original_value in ground_truth.items():
        record = batch[index]
        parameter = record["parameter"]
        unit = record["unit"]
        key = (parameter, unit)

        if key not in results:
            results[key] = {
                "total_missing": 0,
                "recovered": 0,
                "absolute_error": 0.0,
                "squared_error": 0.0
            }

        results[key]["total_missing"] += 1

        if is_missing(record["value"]):
            continue

        predicted_value = float(record["value"])
        error = predicted_value - original_value

        results[key]["recovered"] += 1
        results[key]["absolute_error"] += abs(error)
        results[key]["squared_error"] += error ** 2

    for key, metrics in results.items():
        recovered = metrics["recovered"]
        total_missing = metrics["total_missing"]

        metrics["recovery_rate"] = (
            recovered / total_missing * 100
        )

        if recovered > 0:
            metrics["mae"] = (
                metrics["absolute_error"] / recovered
            )

            metrics["rmse"] = math.sqrt(
                metrics["squared_error"] / recovered
            )
        else:
            metrics["mae"] = None
            metrics["rmse"] = None

    return results

def accumulate_results(total_results, batch_results):
    """Combines evaluation results across multiple batches."""

    for key, metrics in batch_results.items():

        if key not in total_results:
            total_results[key] = {
                "total_missing": 0,
                "recovered": 0,
                "absolute_error": 0.0,
                "squared_error": 0.0
            }

        total_results[key]["total_missing"] += metrics["total_missing"]
        total_results[key]["recovered"] += metrics["recovered"]
        total_results[key]["absolute_error"] += metrics["absolute_error"]
        total_results[key]["squared_error"] += metrics["squared_error"]

    return total_results

def calculate_final_metrics(results):
    """Calculates final accuracy metrics across all batches."""

    for key, metrics in results.items():

        recovered = metrics["recovered"]
        total_missing = metrics["total_missing"]

        metrics["recovery_rate"] = (
            recovered / total_missing * 100
        )

        if recovered > 0:
            metrics["mae"] = (
                metrics["absolute_error"] / recovered
            )

            metrics["rmse"] = math.sqrt(
                metrics["squared_error"] / recovered
            )
        else:
            metrics["mae"] = None
            metrics["rmse"] = None

    return results

def evaluate_single_pass(file_path, method, batch_size=10000):
    """Evaluates a single-pass recovery method using batches."""
    experiment_start = time.perf_counter()

    rejects = []
    rng = random.Random(550)
    state = {}
    total_results = {}

    total_records = 0
    total_missing = 0
    total_recovered = 0
    batch_count = 0
    execution_time = 0.0

    for batch in extract_csv(file_path, batch_size, rejects):

        batch_count += 1
        total_records += len(batch)

        # Introduce missing measurements
        batch, ground_truth = inject_missing(batch, rng)
        total_missing += len(ground_truth)

        # Recover missing measurements
        start = time.perf_counter()

        batch, recovered_count = method(batch, state)

        execution_time += time.perf_counter() - start
        total_recovered += recovered_count

        # Evaluate the current batch
        batch_results = evaluate_recovery(
            batch, ground_truth
        )

        accumulate_results(total_results, batch_results)

    return {
        "total_records": total_records,
        "total_batches": batch_count,
        "total_missing": total_missing,
        "total_recovered": total_recovered,
        "execution_time": execution_time,
        "unique_groups": len(state),
        "rejected_records": len(rejects),
        "accuracy": calculate_final_metrics(total_results),
        "end_to_end_time": time.perf_counter() - experiment_start
    }

def print_results(method_name, results):
    """Displays recovery accuracy and performance results."""

    total_records = results["total_records"]
    total_missing = results["total_missing"]
    total_recovered = results["total_recovered"]
    execution_time = results["execution_time"]
    end_to_end_time = results["end_to_end_time"]

    end_to_end_throughput = (
        total_records / end_to_end_time
        if end_to_end_time > 0 else 0.0
    )

    recovery_rate = (
        total_recovered / total_missing * 100
        if total_missing > 0 else 0.0
    )

    throughput = (
        total_records / execution_time
        if execution_time > 0 else 0.0
    )

    print(f"\n{'=' * 40}")
    print(method_name)
    print(f"{'=' * 40}")

    print("Total batches:", results["total_batches"])
    print("Total records:", total_records)
    print("Injected missing values:", total_missing)
    print("Recovered measurements:", total_recovered)
    print("Unresolved measurements:",
          total_missing - total_recovered)

    print(f"Recovery rate: {recovery_rate:.2f}%")
    print(f"Execution time: {execution_time:.6f} seconds")
    print(f"Throughput: {throughput:,.2f} records/sec")
    print(f"End-to-end time: {end_to_end_time:.6f} seconds")

    print(
        f"End-to-end throughput: "
        f"{end_to_end_throughput:,.2f} records/sec"
    )

    print("Unique measurement groups:",
          results["unique_groups"])

    print("Rejected records:",
          results["rejected_records"])

    print("\nAccuracy Results")

    for key, metrics in results["accuracy"].items():

        print(f"\nParameter: {key[0]}")
        print(f"Unit: {key[1]}")
        print(f"Missing: {metrics['total_missing']}")
        print(f"Recovered: {metrics['recovered']}")
        print(f"Recovery rate: {metrics['recovery_rate']:.2f}%")
        print(f"MAE: {metrics['mae']}")
        print(f"RMSE: {metrics['rmse']}")

def evaluate_two_pass(file_path, batch_size=10000):
    """Evaluates two-pass group mean using batches."""
    experiment_start = time.perf_counter()

    rejects = []
    rng = random.Random(550)
    stats = {}
    total_results = {}

    total_records = 0
    total_missing = 0
    total_recovered = 0
    batch_count = 0
    execution_time = 0.0

    # Pass 1: Collect group statistics
    for batch in extract_csv(file_path, batch_size, rejects):

        batch, ground_truth = inject_missing(batch, rng)

        start = time.perf_counter()

        collect_statistics(batch, stats)

        execution_time += time.perf_counter() - start

    # Reset random generator for identical missing values
    rng = random.Random(550)

    # Reset rejects to avoid counting rejected rows twice
    rejects = []

    # Pass 2: Recover missing measurements
    for batch in extract_csv(file_path, batch_size, rejects):

        batch_count += 1
        total_records += len(batch)

        # Introduce the same missing measurements
        batch, ground_truth = inject_missing(batch, rng)
        total_missing += len(ground_truth)

        # Recover missing measurements
        start = time.perf_counter()

        batch, recovered_count = group_mean(batch, stats)

        execution_time += time.perf_counter() - start
        total_recovered += recovered_count

        # Evaluate the current batch
        batch_results = evaluate_recovery(
            batch, ground_truth
        )

        accumulate_results(total_results, batch_results)

    return {
        "total_records": total_records,
        "total_batches": batch_count,
        "total_missing": total_missing,
        "total_recovered": total_recovered,
        "execution_time": execution_time,
        "unique_groups": len(stats),
        "rejected_records": len(rejects),
        "accuracy": calculate_final_metrics(total_results),
        "end_to_end_time": time.perf_counter() - experiment_start
    }

def check_chronological_order(file_path, batch_size=10000):
    """Checks chronological ordering within measurement groups."""

    rejects = []
    last_timestamps = {}

    total_records = 0
    out_of_order = 0

    for batch in extract_csv(file_path, batch_size, rejects):

        for record in batch:
            key = get_group_key(record)
            timestamp = record["timestamp"]

            total_records += 1

            if key in last_timestamps:
                if timestamp < last_timestamps[key]:
                    out_of_order += 1

            last_timestamps[key] = timestamp

    print("\nDataset:", file_path)
    print("Total records:", total_records)
    print("Unique groups:", len(last_timestamps))
    print("Out-of-order records:", out_of_order)
    print("Rejected records:", len(rejects))

def evaluate_memory(file_path, method, batch_size=10000):
    """Measures peak Python memory usage during recovery."""

    tracemalloc.start()

    try:
        if method == group_mean:
            evaluate_two_pass(file_path, batch_size)
        else:
            evaluate_single_pass(
                file_path, method, batch_size
            )

        current, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    return peak / (1024 ** 2)

def combine_datasets(original_path, missing_path, output_path):
    """
    Combines original valid measurements with exported missing
    hourly records and sorts them chronologically.
    """
    original = pd.read_csv(
        original_path, dtype=str, keep_default_na=False
    )

    missing = pd.read_csv(
        missing_path, dtype=str, keep_default_na=False
    )

    original_count = len(original)

    # Convert measurement values to numeric for validation
    numeric_values = pd.to_numeric(
        original["value"], errors="coerce"
    )

    # Keep only finite numeric measurements that are not sentinels
    valid_mask = (
        numeric_values.notna()
        & numeric_values.abs().lt(float("inf"))
        & ~numeric_values.isin([-999, -9999])
    )

    original = original[valid_mask]

    invalid_count = original_count - len(original)

    # Combine original measurements and missing hourly slots
    combined = pd.concat(
        [original, missing], ignore_index=True
    )

    # Remove duplicate measurement slots, preferring original readings
    combined = combined.drop_duplicates(
        subset=["station_id", "parameter", "unit", "timestamp"],
        keep="first"
    )

    # Sort chronologically within each measurement group
    combined = combined.sort_values(
        ["station_id", "parameter", "unit", "timestamp"]
    )

    # Save the combined dataset
    combined.to_csv(output_path, index=False)

    print("\nDataset Combination Results")
    print("Original records:", original_count)
    print("Invalid records removed:", invalid_count)
    print("Valid original records:", len(original))
    print("Exported missing slots:", len(missing))
    print("Combined records:", len(combined))
    print("Remaining blank values:", (combined["value"] == "").sum())
    print("Output saved to:", output_path)

def recover_dataset(file_path, output_path, method, batch_size=10000):

    """
    Recovers missing measurements using the selected recovery
    method and writes the resulting records to a CSV file.
    """
    start = time.perf_counter()

    rejects = []
    state = {}

    total_records = 0
    total_missing = 0
    total_recovered = 0
    batch_count = 0

    columns = [
        "station_id",
        "location",
        "timestamp",
        "parameter",
        "value",
        "unit"
    ]

    # Collect group statistics if using two-pass group mean
    if method == group_mean:
        for batch in extract_csv(file_path, batch_size, rejects):
            collect_statistics(batch, state)

        rejects = []

    # Recover measurements and write batches to CSV
    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore"
        )

        writer.writeheader()

        for batch in extract_csv(file_path, batch_size, rejects):

            batch_count += 1
            total_records += len(batch)

            # Count missing measurements before recovery
            total_missing += sum(
                is_missing(record["value"])
                for record in batch
            )

            # Apply the selected recovery method
            batch, recovered_count = method(batch, state)

            total_recovered += recovered_count

            # Write the recovered batch to the output CSV
            writer.writerows(batch)

    elapsed = time.perf_counter() - start

    recovery_rate = (
        total_recovered / total_missing * 100
        if total_missing > 0 else 0.0
    )

    print("\nDataset Recovery Results")
    print("Method:", method.__name__)
    print("Total batches:", batch_count)
    print("Total records:", total_records)
    print("Original missing measurements:", total_missing)
    print("Recovered measurements:", total_recovered)
    print("Unresolved measurements:", total_missing - total_recovered)
    print(f"Recovery rate: {recovery_rate:.2f}%")
    print(f"Execution time: {elapsed:.4f} seconds")
    print(f"Throughput: {total_records / elapsed:,.2f} records/sec")
    print("Rejected records:", len(rejects))
    print("Output saved to:", output_path)

if __name__ == "__main__":

    combine_datasets(
        "data/processed/epa_2025_all.csv",
        "data/processed/epa_missing_slots.csv",
        "data/processed/epa_combined_full.csv"
    )

    recover_dataset(
        "data/processed/epa_combined_full.csv",
        "data/processed/epa_recovered_full.csv",
        forward_fill,
        batch_size=10000
    )