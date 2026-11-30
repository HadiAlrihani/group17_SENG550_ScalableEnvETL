'''
Runs the team's cleaning stages on one input and times each stage, with a quality
report before and after:

    quality before -> export_missing (Hasan) -> combine + recover (Samson) -> quality after

Each stage runs as its own process so its peak memory can be measured.

Run from the project root:
    python evaluation/pipeline_stages.py data/processed/epa_stations_subset.csv --label clean_100st
Output: results/pipeline_stages.csv, plus before/after rows in results/quality_report.csv
'''

import argparse
import csv
import os
import shutil
import sys
import time

import psutil

PY = sys.executable
OUT_PATH = "results/pipeline_stages.csv"
MISSING_OUT = "data/processed/epa_missing_slots.csv"  # fixed by export_missing.py


def run_stage(cmd):
    '''Runs a command, polling its memory. Returns (seconds, peak MB).'''
    start = time.perf_counter()
    proc = psutil.Popen(cmd, stdout=open(os.devnull, "w"))
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, proc.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.05)
    if proc.wait() != 0:
        raise RuntimeError(f"stage failed: {' '.join(cmd)}")
    return time.perf_counter() - start, peak / 1024 / 1024


def count_rows(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    missing = f"data/processed/{args.label}_missing_slots.csv"
    combined = f"data/processed/{args.label}_combined.csv"
    recovered = f"data/processed/{args.label}_recovered.csv"
    samson = "import sys; sys.path.insert(0, 'src'); import modify_missing as m; "

    stages = [
        ("quality_before", [PY, "evaluation/quality_report.py", args.path, "--label", f"{args.label}_before"],
         args.path, None),
        ("export_missing", [PY, "src/export_missing.py", args.path], args.path, MISSING_OUT),
        ("combine", [PY, "-c", samson + f"m.combine_datasets('{args.path}', '{missing}', '{combined}')"],
         args.path, combined),
        ("recover", [PY, "-c", samson + f"m.recover_dataset('{combined}', '{recovered}', m.forward_fill)"],
         combined, recovered),
        ("quality_after", [PY, "evaluation/quality_report.py", recovered, "--label", f"{args.label}_after"],
         recovered, None),
    ]

    new_file = not os.path.exists(OUT_PATH)
    with open(OUT_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label", "stage", "seconds", "peak_mb", "rows_in", "rows_out"])

        for name, cmd, src, dst in stages:
            seconds, peak = run_stage(cmd)
            if name == "export_missing":
                shutil.move(MISSING_OUT, missing)
                dst = missing
            rows_in = count_rows(src)
            rows_out = count_rows(dst) if dst else ""
            writer.writerow([args.label, name, round(seconds, 2), round(peak, 1), rows_in, rows_out])
            f.flush()
            print(f"{name:15s} {seconds:7.2f}s  peak {peak:7.1f} MB  rows in {rows_in:,}"
                  + (f"  out {rows_out:,}" if dst else ""))


if __name__ == "__main__":
    main()
