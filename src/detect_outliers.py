'''
ML outlier detection (Isolation Forest) for the EPA hourly dataset.

Catches subtle outliers that fixed range limits miss: readings that jump away from
their station's surrounding hours but stay inside the valid range.
'''

import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support

SEED = 550
RATE = 0.01  # share of rows planted as outliers, and share flagged per parameter


def load(path):
    df = pd.read_csv(path, usecols=["station_id", "timestamp", "parameter", "value"],
                     dtype=str, keep_default_na=False)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df.loc[df["value"].isin([-999, -9999]), "value"] = np.nan
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["value", "ts"])
    df = df.drop_duplicates(["station_id", "parameter", "ts"])
    return df.sort_values(["station_id", "parameter", "ts"]).reset_index(drop=True)


def inject(df):
    """Plants in-range outliers; returns the changed df and a 0/1 label array."""
    rng = np.random.default_rng(SEED)
    df = df.copy()
    label = np.zeros(len(df), dtype=int)
    idx = rng.choice(len(df), size=int(len(df) * RATE), replace=False)
    sign = rng.choice([-1, 1], size=len(idx))
    v = df["value"].values.copy()
    for i, s in zip(idx, sign):
        p = df["parameter"].iat[i]
        if p == "temp":
            v[i] = v[i] + s * 15
        elif p == "humidity":
            v[i] = np.clip(v[i] + s * 35, 0, 100)
        else:  # pm2.5
            v[i] = v[i] * 4 + 40
        label[i] = 1
    df["value"] = v
    return df, label


def features(df):
    g = df.groupby(["station_id", "parameter"], sort=False)["value"]
    med = g.transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
    scale = g.transform(lambda s: (s - s.median()).abs().median()).clip(lower=0.5)
    dev = (df["value"] - med).fillna(0)
    X = pd.DataFrame({
        "dev": dev,
        "dev_scaled": dev / scale,
        "d_prev": (df["value"] - g.shift(1)).fillna(0),
        "d_next": (df["value"] - g.shift(-1)).fillna(0),
        "value": df["value"],
        "scale": scale,
        "hour": df["ts"].dt.hour,
    })
    return X


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/epa_stations_subset.csv"
    t0 = time.perf_counter()
    clean = load(path)
    df, label = inject(clean)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    X = features(df)
    t_feat = time.perf_counter() - t0

    ml = np.zeros(len(df), dtype=int)
    base = np.zeros(len(df), dtype=int)
    t0 = time.perf_counter()
    t_fit = 0.0
    for p in df["parameter"].unique():
        m = (df["parameter"] == p).values
        Xp = X[m]

        tf = time.perf_counter()
        iso = IsolationForest(n_estimators=100, contamination=RATE,
                              random_state=SEED, n_jobs=-1)
        ml[m] = (iso.fit_predict(Xp) == -1).astype(int)
        t_fit += time.perf_counter() - tf

        score = Xp["dev_scaled"].abs().values
        base[m] = (score >= np.quantile(score, 1 - RATE)).astype(int)
    t_total = time.perf_counter() - t0

    print(f"{len(df):,} rows, {int(label.sum()):,} outliers planted")
    for name, pred in (("Isolation Forest", ml), ("Baseline rule", base)):
        pr, rc, f1, _ = precision_recall_fscore_support(
            label, pred, average="binary", zero_division=0)
        print(f"{name:17s} precision={pr:.3f} recall={rc:.3f} f1={f1:.3f}")

    print("per parameter F1 (ML / baseline):")
    for p in df["parameter"].unique():
        m = (df["parameter"] == p).values
        f_ml = precision_recall_fscore_support(label[m], ml[m], average="binary", zero_division=0)[2]
        f_bs = precision_recall_fscore_support(label[m], base[m], average="binary", zero_division=0)[2]
        print(f"  {p:9s} {f_ml:.3f} / {f_bs:.3f}")

    print(f"timing: load+inject={t_load:.1f}s features={t_feat:.1f}s "
          f"fit+predict={t_total:.1f}s (model fit {t_fit:.1f}s)")


if __name__ == "__main__":
    main()