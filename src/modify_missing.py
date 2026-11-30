import math
from copy import deepcopy
import csv
import random
import time
from ingest import extract_csv
import tracemalloc

"""
Handles missing environmental measurements using
imputation techniques while supporting batch processing.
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

if __name__ == "__main__":

    datasets = [
        "data/processed/epa_10k.csv",
        "data/processed/epa_100k.csv",
        "data/processed/epa_1m.csv",
        "data/processed/epa_5m.csv"
    ]

    methods = {
        "Running Mean": running_mean,
        "Forward Fill": forward_fill,
        "Two-Pass Group Mean": group_mean
    }

    batch_size = 10000

    for file_path in datasets:

        print("\n" + "#" * 60)
        print("Dataset:", file_path)
        print("#" * 60)

        for method_name, method in methods.items():

            peak_memory = evaluate_memory(
                file_path, method, batch_size
            )

            print(f"\nMethod: {method_name}")
            print(f"Peak memory usage: {peak_memory:.2f} MiB")
            
# if __name__ == "__main__":
#     file_path = "data/processed/epa_10k.csv"

#     with open(file_path, newline="", encoding="utf-8") as f:
#         batch = list(csv.DictReader(f))

#     # Introduce missing measurements
#     batch, ground_truth = inject_missing(batch)

#     # Running mean
#     running_batch = deepcopy(batch)

#     start = time.perf_counter()

#     running_batch, running_count = running_mean(
#         running_batch, {}
#     )

#     running_time = time.perf_counter() - start


#     # Forward fill
#     forward_batch = deepcopy(batch)

#     start = time.perf_counter()

#     forward_batch, forward_count = forward_fill(
#         forward_batch, {}
#     )

#     forward_time = time.perf_counter() - start


#     # Two-pass group mean
#     mean_batch = deepcopy(batch)
#     stats = {}

#     start = time.perf_counter()

#     collect_statistics(mean_batch, stats)
#     mean_batch, mean_count = group_mean(mean_batch, stats)

#     mean_time = time.perf_counter() - start

#     # Store results from all three methods
#     methods = {
#         "Running Mean": (running_batch, running_count),
#         "Forward Fill": (forward_batch, forward_count),
#         "Two-Pass Group Mean": (mean_batch, mean_count)
#     }

#     print("Total records:", len(batch))
#     print("Injected missing values:", len(ground_truth))

#     # Evaluate each method
#     for method, (recovered_batch, recovered_count) in methods.items():

#         results = evaluate_recovery(
#             recovered_batch, ground_truth
#         )

#         print(f"\n{'=' * 40}")
#         print(method)
#         print(f"{'=' * 40}")

#         print("Recovered measurements:", recovered_count)
#         print(
#             f"Overall recovery rate: "
#             f"{recovered_count / len(ground_truth) * 100:.2f}%"
#         )

#         for key, metrics in results.items():
#             print(f"\nParameter: {key[0]}")
#             print(f"Unit: {key[1]}")
#             print(f"Missing: {metrics['total_missing']}")
#             print(f"Recovered: {metrics['recovered']}")
#             print(f"Recovery rate: {metrics['recovery_rate']:.2f}%")
#             print(f"MAE: {metrics['mae']}")
#             print(f"RMSE: {metrics['rmse']}")

#     print("\n========================================")
#     print("Performance Comparison")
#     print("========================================")

#     execution_times = {
#         "Running Mean": running_time,
#         "Forward Fill": forward_time,
#         "Two-Pass Group Mean": mean_time
#     }

#     for method, elapsed in execution_times.items():
#         throughput = len(batch) / elapsed

#         print(f"\nMethod: {method}")
#         print(f"Execution time: {elapsed:.6f} seconds")
#         print(f"Throughput: {throughput:,.2f} records/sec")