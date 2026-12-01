'''
Makes the report figures from the CSVs in results/.

Run from the project root: python evaluation/plots.py
Output: results/figures/*.png and *.pdf
'''

import os

import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "results/figures"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def thousands(v, _):
    return "0" if v == 0 else f"{v / 1000:g}K"


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def line(ax, x, y, label=None):
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.5, label=label)


def scalability():
    df = pd.read_csv("results/benchmark_scalability.csv")
    df = df[df["slice"].isin(["10k", "100k", "1m", "5m"])]
    m = df.groupby("slice", sort=False)[["rows", "total_s", "rows_per_s", "peak_rss_mb"]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, col, title, ylabel in [
        (axes[0], "total_s", "(a) Total time", "seconds"),
        (axes[1], "rows_per_s", "(b) Throughput", "rows / second"),
        (axes[2], "peak_rss_mb", "(c) Peak memory", "MB"),
    ]:
        line(ax, m["rows"], m[col])
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("rows")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.01, 100)
    axes[1].yaxis.set_major_formatter(thousands)
    save(fig, "fig_scalability")


def etl_stages():
    df = pd.read_csv("results/benchmark_scalability.csv")
    m = df.groupby("slice", sort=False)[["extract_s", "transform_s", "load_s"]].mean()
    rows = [("1M random rows", "1m"), ("100 stations, clean", "clean_100st"),
            ("100 stations, faulted", "faulted_100st")]
    m = m.loc[[key for _, key in rows]]
    parts = [("Extract", "extract_s", BLUE), ("Transform (validate + forward fill)", "transform_s", ORANGE),
             ("Load", "load_s", AQUA)]

    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    labels = [label for label, _ in rows]
    left = pd.Series(0.0, index=m.index)
    for name, col, color in parts:
        ax.barh(labels, m[col], left=left, color=color, height=0.55,
                edgecolor="white", linewidth=2, label=name)
        left += m[col]
    for i, total in enumerate(left):
        share = m["transform_s"].iloc[i] / total
        ax.text(total + 0.05, i, f"{total:.1f}s ({share:.0%} transform)", va="center", color=TEXT, fontsize=8)
    ax.set_xlim(0, left.max() * 1.35)
    ax.set_xlabel("seconds")
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=8, handlelength=1)
    save(fig, "fig_etl_stages")


def batch_size():
    df = pd.read_csv("results/batch_size.csv")
    m = df.groupby("batch_size")[["rows_per_s", "peak_rss_mb"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, col, title, ylabel in [
        (axes[0], "rows_per_s", "(a) Throughput", "rows / second"),
        (axes[1], "peak_rss_mb", "(b) Peak memory", "MB"),
    ]:
        line(ax, m.index, m[col])
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("batch size (rows)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].yaxis.set_major_formatter(thousands)
    best = m["rows_per_s"].idxmax()
    axes[0].set_ylim(0, m["rows_per_s"].max() * 1.18)
    axes[0].annotate(f"best: {best:,}", (best, m.loc[best, "rows_per_s"]),
                     xytext=(0, 8), textcoords="offset points", ha="center", color=TEXT, fontsize=8)
    save(fig, "fig_batch_size")


def load_steps():
    df = pd.read_csv("results/load_step_profile.csv").set_index("batch_size")
    parts = [
        ("Build CSV buffer (Python)", df["buffer"], BLUE),
        ("COPY into staging", df["copy"], ORANGE),
        ("INSERT ... ON CONFLICT", df["insert"], AQUA),
        ("Other (temp table, commit)", df["temp_table"] + df["commit"], YELLOW),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    labels = [f"{b:,}" for b in df.index]
    left = pd.Series(0.0, index=df.index)
    for name, values, color in parts:
        ax.barh(labels, values, left=left, color=color, height=0.55,
                edgecolor="white", linewidth=2, label=name)
        left += values
    for i, total in enumerate(left):
        ax.text(total + 0.05, i, f"{total:.1f}s", va="center", color=TEXT, fontsize=8)
    ax.set_xlabel("seconds to load 1M rows")
    ax.set_ylabel("batch size")
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=8, handlelength=1)
    save(fig, "fig_load_steps")


def quality():
    df = pd.read_csv("results/quality_report.csv").set_index("label")
    faulted = df.loc["faulted_subset_100st"]
    issues = ["blank", "non_numeric", "sentinel", "out_of_range", "duplicate"]
    planted = 10_286

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.4, 1]})

    ax = axes[0]
    found = [int(faulted[i]) for i in issues]
    ax.bar(issues, found, color=BLUE, width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(found):
        ax.text(i, v + planted * 0.03, f"{v:,}", ha="center", color=TEXT, fontsize=8)
    ax.set_title(f"(a) Faults found ({planted:,} planted per type)", loc="left")
    ax.set_ylabel("rows")
    ax.set_ylim(0, planted * 1.2)
    ax.yaxis.set_major_formatter(thousands)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    rows = [("Clean subset", "clean_subset_100st"), ("Faulted subset", "faulted_subset_100st"),
            ("Full 2025 data", "raw_full_2025")]
    vals = [df.loc[key, "missing_slot_pct"] for _, key in rows]
    ax.barh([r[0] for r in rows], vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.1, i, f"{v:.2f}%", va="center", color=TEXT, fontsize=8)
    ax.set_title("(b) Missing hourly slots", loc="left")
    ax.set_xlabel("% of expected hourly readings")
    ax.set_xlim(0, max(vals) * 1.3)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    save(fig, "fig_quality")


def spark():
    # median because the first run in each session is slower (JVM warm-up)
    df = pd.read_csv("results/spark_vs_python.csv")
    m = df.groupby(["engine", "size"], sort=False)[["rows", "seconds"]].median().reset_index()
    cores = pd.read_csv("results/spark_cores.csv").groupby("cores")["seconds"].median()
    speedup = cores.loc[1] / cores

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))

    ax = axes[0]
    for engine, label, color, at, offset in [
        ("python", "Python (1 core)", BLUE, 1, (10, -12)),
        ("spark_8", "Spark (8 cores)", ORANGE, 0, (0, 8)),
    ]:
        d = m[m["engine"] == engine]
        ax.plot(d["rows"], d["seconds"], color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(label, (d["rows"].iloc[at], d["seconds"].iloc[at]), xytext=offset,
                    textcoords="offset points", ha="left", color=TEXT, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 30)
    ax.set_title("(a) Quality check time vs data size", loc="left")
    ax.set_xlabel("rows")
    ax.set_ylabel("seconds")

    ax = axes[1]
    ax.plot(cores.index, cores.index, color=TEXT_2, linewidth=1, linestyle="--", label="ideal (linear)")
    ax.plot(cores.index, speedup, color=ORANGE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.5, label="Spark, 5M rows")
    for c, s in speedup.items():
        ax.annotate(f"{s:.1f}x", (c, s), xytext=(6, -12), textcoords="offset points", color=TEXT, fontsize=8)
    ax.set_xticks(cores.index)
    ax.set_xlim(0.5, 9)
    ax.set_title("(b) Speedup vs cores", loc="left")
    ax.set_xlabel("cores")
    ax.set_ylabel("speedup over 1 core")
    ax.set_ylim(0, 9)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig_spark")


def paired_bars(ax, labels, before, after):
    x = range(len(labels))
    w = 0.38
    ax.bar([i - w / 2 for i in x], before, width=w, color=BLUE, edgecolor="white", linewidth=2, label="before")
    ax.bar([i + w / 2 for i in x], after, width=w, color=ORANGE, edgecolor="white", linewidth=2, label="after")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8, ncol=2, handlelength=1)


def before_after():
    q = pd.read_csv("results/quality_report.csv").drop_duplicates("label", keep="last").set_index("label")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})

    ax = axes[0]
    runs = [("Clean\n100 st.", "clean_100st"), ("Faulted\n100 st.", "faulted_100st"), ("Full\n2025", "full_2025")]
    before = [q.loc[f"{k}_before", "missing_slot_pct"] for _, k in runs]
    after = [q.loc[f"{k}_after", "missing_slot_pct"] for _, k in runs]
    paired_bars(ax, [r[0] for r in runs], before, after)
    for i, v in enumerate(after):
        ax.text(i + 0.19, v + 0.12, f"{v:.2f}%", ha="center", color=TEXT, fontsize=7)
    ax.set_title("(a) Missing hourly slots", loc="left")
    ax.set_ylabel("% of expected hours")
    ax.set_ylim(0, max(before) * 1.3)

    ax = axes[1]
    issues = ["blank", "non_numeric", "sentinel", "out_of_range", "duplicate"]
    before = [q.loc["faulted_100st_before", i] for i in issues]
    after = [q.loc["faulted_100st_after", i] for i in issues]
    paired_bars(ax, issues, before, after)
    for i, v in enumerate(after):
        ax.text(i + 0.19, v + 200, f"{int(v):,}", ha="center", color=TEXT, fontsize=7)
    ax.set_title("(b) Faulted subset: issues by type", loc="left")
    ax.set_ylabel("rows")
    ax.set_ylim(0, max(before + after) * 1.25)
    ax.yaxis.set_major_formatter(thousands)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    save(fig, "fig_before_after")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Saving figures to {OUT_DIR}/")
    scalability()
    etl_stages()
    batch_size()
    load_steps()
    quality()
    spark()
    before_after()


if __name__ == "__main__":
    main()
