'''
Runs the validation and quality stages in order and times each one.

Stages (each is the same script you can run on its own):
  1. validate        row checks (the ones the ETL calls before loading)
  2. detect_missing  ML model for missing hours
  3. detect_outliers ML model for outliers
  4. export_missing  list of missing hours for imputation
'''

import csv
import os
import subprocess
import sys
import time

OUT_PATH = "results/hasan_stage_timing.csv"


def run_stage(name, cmd):
    print(f"\n=== {name} ===", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run(cmd)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"\nStage '{name}' failed (exit code {result.returncode}). Stopping.")
        sys.exit(result.returncode)
    return elapsed


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else "data/processed/epa_stations_subset.csv"
    py = sys.executable

    stages = []
    if "--etl" in sys.argv:
        stages.append(("etl", [py, "src/ETL.py", path, "pipeline_test", "40000"]))
    stages += [
        ("validate", [py, "src/validate.py", path]),
        ("detect_missing", [py, "src/detect_missing.py", path]),
        ("detect_outliers", [py, "src/detect_outliers.py", path]),
        ("export_missing", [py, "src/export_missing.py", path]),
    ]

    timings = []
    t_all = time.perf_counter()
    for name, cmd in stages:
        timings.append((name, run_stage(name, cmd)))
    total = time.perf_counter() - t_all

    print("\n=== timing summary ===")
    for name, sec in timings:
        print(f"{name:16s} {sec:8.1f}s")
    print(f"{'total':16s} {total:8.1f}s")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input_file", "stage", "seconds"])
        for name, sec in timings:
            w.writerow([path, name, f"{sec:.1f}"])
        w.writerow([path, "total", f"{total:.1f}"])
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()