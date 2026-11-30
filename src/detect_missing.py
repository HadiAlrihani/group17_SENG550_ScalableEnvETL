'''
ML-based missing-data detection for the EPA hourly dataset.

Idea: build the full expected hourly grid per (station_id, parameter). Slots with no
valid reading are labelled "missing" (free ground truth). A classifier then learns to
predict missingness from CONTEXT ONLY (neighbouring slots, history, time features),
never from the slot's own value. It is compared against a simple rule baseline.

Usage:
    python src/detect_missing.py data/processed/epa_100k.csv
    python src/detect_missing.py --table ingested_csv      # read from Postgres
'''

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit


def load(args):
    if args.table:
        from loader import get_connection
        conn = get_connection()
        df = pd.read_sql(
            f'SELECT station_id, parameter, "timestamp", value FROM "{args.table}"', conn
        )
    else:
        df = pd.read_csv(args.path, usecols=["station_id", "parameter", "timestamp", "value"])

    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # unparsable -> NaN (explicit missing)
    df.loc[df["value"].isin([-999, -9999]), "value"] = np.nan  # sentinel values -> missing
    return df.dropna(subset=["ts"])


def presence_features(present):
    """Context features for one station/parameter series (bool Series on an hourly index)."""
    p = present.astype(float)
    f = pd.DataFrame(index=p.index)
    for k in (1, 2, 3):
        f[f"prev{k}"] = p.shift(k)
        f[f"next{k}"] = p.shift(-k)
    # Reporting rate in the surrounding 24h, built from shifted series so the slot itself is excluded.
    f["rate_prev24"] = p.shift(1).rolling(24, min_periods=1).mean()
    f["rate_next24"] = p[::-1].shift(1).rolling(24, min_periods=1).mean()[::-1]
    # Length of the missing streak just before / just after this slot (slot itself excluded).
    miss = 1.0 - p
    run_back = miss.groupby(p.cumsum()).cumsum()
    run_fwd = miss[::-1].groupby(p[::-1].cumsum()).cumsum()[::-1]
    f["run_prev"] = run_back.shift(1)
    f["run_next"] = run_fwd.shift(-1)
    f["hour"] = p.index.hour
    f["dow"] = p.index.dayofweek
    f["month"] = p.index.month
    return f


def build_grid(df):
    frames = []
    for (station, param), g in df.groupby(["station_id", "parameter"]):
        s = g.groupby("ts")["value"].first()
        full = pd.date_range(s.index.min(), s.index.max(), freq="h")
        s = s.reindex(full)
        present = s.notna()
        # Neighbouring values (context only, not the slot's own value).
        f = presence_features(present)
        f["nbr_mean"] = pd.concat([s.shift(1), s.shift(-1)], axis=1).mean(axis=1)
        f["station_id"] = station
        f["parameter"] = param
        f["missing"] = (~present).astype(int)
        frames.append(f)
    grid = pd.concat(frames)
    grid["parameter"] = grid["parameter"].astype("category").cat.codes
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--table")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df = load(args)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    grid = build_grid(df)
    t_grid = time.perf_counter() - t0
    print(f"{len(df):,} rows -> {len(grid):,} grid slots, "
          f"{grid['missing'].mean():.1%} missing")

    feats = [c for c in grid.columns if c not in ("station_id", "missing")]
    X, y, groups = grid[feats], grid["missing"], grid["station_id"]

    # Split by station so we test on stations the model has never seen.
    tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=550).split(X, y, groups))
    fit_i, val_i = next(GroupShuffleSplit(test_size=0.2, random_state=550).split(
        X.iloc[tr], y.iloc[tr], groups.iloc[tr]))
    fit_idx, val_idx = tr[fit_i], tr[val_i]

    t0 = time.perf_counter()
    model = HistGradientBoostingClassifier(random_state=550)
    model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    t_train = time.perf_counter() - t0

    # Pick the decision threshold on validation stations (not the test stations).
    pv = model.predict_proba(X.iloc[val_idx])[:, 1]
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t = max(thresholds, key=lambda t: f1_score(y.iloc[val_idx], (pv >= t).astype(int)))
    print(f"chosen threshold: {best_t:.2f}")

    t0 = time.perf_counter()
    pred = (model.predict_proba(X.iloc[te])[:, 1] >= best_t).astype(int)
    t_pred = time.perf_counter() - t0

    # Baseline rule: flag a slot missing if the previous slot is missing (persistence).
    base = (X.iloc[te]["prev1"] == 0).astype(int)

    for name, p in (("ML model", pred), ("Baseline", base)):
        pr, rc, f1, _ = precision_recall_fscore_support(
            y.iloc[te], p, average="binary", zero_division=0
        )
        print(f"{name:9s} precision={pr:.3f} recall={rc:.3f} f1={f1:.3f}")

    print(f"timing: load={t_load:.1f}s grid={t_grid:.1f}s train={t_train:.1f}s predict={t_pred:.1f}s")


if __name__ == "__main__":
    main()