'''
Plants known faults in a copy of the data, runs automated validation checks over it,
and scores detection against the log of what was planted.

Faults (each ~1% of rows): sentinel (-999), blank, non_numeric, out_of_range,
spike (pm2.5 only, stays inside the valid range), duplicate (appended copies).

Input:   a converted EPA csv (station_id, location, timestamp, parameter, value, unit)
Outputs: data/processed/epa_faulted.csv   (faulted copy, can be fed to the ETL)
         data/processed/fault_log.csv     (row_id = 0-based data row, fault type)

Run from the project root:
    python src/inject_and_validate.py data/processed/epa_stations_subset.csv
'''

import sys
import time

import numpy as np
import pandas as pd

SEED = 550
RATE = 0.01
OUT_DATA = "data/processed/epa_faulted.csv"
OUT_LOG = "data/processed/fault_log.csv"

RANGES = {"temp": (-60, 60), "humidity": (0, 105), "pm2.5": (-20, 1000)}  # temp in C
BAD_VALUE = {"temp": "85", "humidity": "150", "pm2.5": "5000"}
SENTINELS = (-999, -9999)
FAULTS = ["blank", "non_numeric", "sentinel", "out_of_range", "duplicate", "spike"]


def inject(df):
    rng = np.random.default_rng(SEED)
    df = df.copy()
    vc = df.columns.get_loc("value")
    k = int(len(df) * RATE)
    perm = rng.permutation(len(df))
    used = np.zeros(len(df), dtype=bool)
    log = {}

    def take(pool=perm):
        ids = pool[~used[pool]][:k]
        used[ids] = True
        return ids

    ids = take()
    df.iloc[ids, vc] = "-999"
    log.update({int(i): "sentinel" for i in ids})

    ids = take()
    df.iloc[ids, vc] = ""
    log.update({int(i): "blank" for i in ids})

    ids = take()
    df.iloc[ids, vc] = rng.choice(["abc", "N/A", "--"], size=len(ids))
    log.update({int(i): "non_numeric" for i in ids})

    ids = take()
    df.iloc[ids, vc] = df["parameter"].iloc[ids].map(BAD_VALUE).values
    log.update({int(i): "out_of_range" for i in ids})

    # Spikes: pm2.5 only, value jumps but stays under the range limit.
    ids = take(perm[df["parameter"].values[perm] == "pm2.5"])
    orig = pd.to_numeric(df["value"].iloc[ids], errors="coerce")
    df.iloc[ids, vc] = (orig * 8 + 100).round(1).astype(str).values
    log.update({int(i): "spike" for i in ids})

    # Duplicates: append exact copies of untouched rows.
    ids = take()
    copies = df.iloc[ids].copy()
    copies.index = range(len(df), len(df) + len(copies))
    log.update({int(i): "duplicate" for i in copies.index})
    return pd.concat([df, copies]), log


def validate(df):
    """Returns a Series with the detected fault type per row ('' = clean)."""
    v = df["value"]
    num = pd.to_numeric(v, errors="coerce")
    flag = pd.Series("", index=df.index, dtype=object)

    blank = v.str.strip() == ""
    flag[blank] = "blank"
    flag[~blank & num.isna()] = "non_numeric"
    flag[num.isin(SENTINELS)] = "sentinel"

    lo = df["parameter"].map({p: r[0] for p, r in RANGES.items()})
    hi = df["parameter"].map({p: r[1] for p, r in RANGES.items()})
    out = num.notna() & ~num.isin(SENTINELS) & ((num < lo) | (num > hi))
    flag[out] = "out_of_range"

    dup = df.duplicated(["station_id", "timestamp", "parameter"], keep="first") & (flag == "")
    flag[dup] = "duplicate"

    # Spike: pm2.5 reading far above the median of its surrounding 7 hours.
    mask = (df["parameter"] == "pm2.5") & (flag == "")
    tmp = pd.DataFrame({"st": df["station_id"][mask], "ts": df["timestamp"][mask],
                        "v": num[mask]}).sort_values(["st", "ts"])
    med = tmp.groupby("st")["v"].transform(
        lambda s: s.rolling(7, center=True, min_periods=3).median())
    flag.loc[tmp.index[(tmp["v"] - med) > 50]] = "spike"
    return flag


def score(flag, log):
    truth = pd.Series("", index=flag.index, dtype=object)
    truth.loc[list(log.keys())] = list(log.values())

    print(f"{'fault':13s} {'planted':>8s} {'precision':>10s} {'recall':>8s} {'f1':>7s}")
    for t in FAULTS:
        tp = ((flag == t) & (truth == t)).sum()
        fp = ((flag == t) & (truth != t)).sum()
        fn = ((flag != t) & (truth == t)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"{t:13s} {int((truth == t).sum()):8d} {p:10.3f} {r:8.3f} {f1:7.3f}")

    any_flag, any_true = flag != "", truth != ""
    p = (any_flag & any_true).sum() / max(any_flag.sum(), 1)
    r = (any_flag & any_true).sum() / max(any_true.sum(), 1)
    print(f"{'ANY FAULT':13s} {int(any_true.sum()):8d} {p:10.3f} {r:8.3f} {2*p*r/max(p+r,1e-9):7.3f}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/epa_stations_subset.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    faulted, log = inject(df)
    faulted.to_csv(OUT_DATA, index=False)
    pd.Series(log, name="fault").rename_axis("row_id").sort_index().to_csv(OUT_LOG)
    print(f"{len(df):,} clean rows -> {len(faulted):,} rows, {len(log):,} faults planted")

    t0 = time.perf_counter()
    flag = validate(faulted)
    elapsed = time.perf_counter() - t0
    score(flag, log)
    print(f"validation: {elapsed:.1f}s ({len(faulted) / elapsed:,.0f} rows/sec)")


if __name__ == "__main__":
    main()