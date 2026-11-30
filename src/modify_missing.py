import math
from copy import deepcopy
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

if __name__ == "__main__":
    batch = [
        # Temperature
        {"station_id": "S1", "parameter": "temp",
         "value": "20", "unit": "C"},

        {"station_id": "S1", "parameter": "temp",
         "value": "24", "unit": "C"},

        {"station_id": "S1", "parameter": "temp",
         "value": "", "unit": "C"},

        # PM2.5
        {"station_id": "S1", "parameter": "pm2.5",
         "value": "10", "unit": "ug/m3"},

        {"station_id": "S1", "parameter": "pm2.5",
         "value": "14", "unit": "ug/m3"},

        {"station_id": "S1", "parameter": "pm2.5",
         "value": "", "unit": "ug/m3"},

        # Relative humidity
        {"station_id": "S1", "parameter": "humidity",
         "value": "60", "unit": "%"},

        {"station_id": "S1", "parameter": "humidity",
         "value": "70", "unit": "%"},

        {"station_id": "S1", "parameter": "humidity",
         "value": "", "unit": "%"}
    ]

    # Running mean
    running_batch, running_count = running_mean(
        deepcopy(batch), {}
    )

    # Forward fill
    forward_batch, forward_count = forward_fill(
        deepcopy(batch), {}
    )

    # Two-pass group mean
    mean_batch = deepcopy(batch)
    stats = {}

    collect_statistics(mean_batch, stats)
    mean_batch, mean_count = group_mean(mean_batch, stats)

    # Display results
    for i in range(len(batch)):
        print(
            f"Parameter: {batch[i]['parameter']} | "
            f"Original: {batch[i]['value']!r} | "
            f"Running mean: {running_batch[i]['value']!r} | "
            f"Forward fill: {forward_batch[i]['value']!r} | "
            f"Group mean: {mean_batch[i]['value']!r}"
        )

    print("\nRunning mean imputed:", running_count)
    print("Forward fill imputed:", forward_count)
    print("Group mean imputed:", mean_count)