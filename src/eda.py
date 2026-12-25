"""Figures and tables for the exploratory analysis (development years only).

Usage:  python -m src.eda      # writes reports/figures/*.png
"""
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.config import CORE_FEATURES, ECOLI_THRESHOLD, REPORTS_DIR
from src.data_preprocessing import load_analysis

FIGURES = REPORTS_DIR / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # Virginia is always blue, Indiana always orange
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#d6e6fa", BLUE, "#0c2f5c"])
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
LABELS = {
    "temperature_c": "Water temperature (°C)", "ph": "pH",
    "dissolved_oxygen_mgl": "Dissolved oxygen (mg/L)", "conductance_uscm": "Conductance (µS/cm)",
    "turbidity_ntu": "Turbidity (NTU)", "tss_mgl": "Suspended solids (mg/L)",
    "hardness_mgl": "Hardness (mg/L)", "chloride_mgl": "Chloride (mg/L)",
    "sulfate_mgl": "Sulfate (mg/L)", "nitrate_mgl": "Nitrate (mg/L as N)",
}
LINEAR = {"temperature_c", "ph", "dissolved_oxygen_mgl"}  # the rest are skewed: log scale

plt.rcParams.update({
    "figure.facecolor": "white", "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "figure.constrained_layout.use": True})


def percent_axis(axis):
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


# ---------- tables ----------

def summary(t):
    out = t[list(LABELS)].describe(percentiles=[.25, .5, .75]).T
    out["missing"] = t[list(LABELS)].isna().mean()
    out["skew"] = t[list(LABELS)].skew()
    return out.round(2)


def duplicates(t):
    readings = t.dropna(subset=CORE_FEATURES)
    return pd.Series({
        "repeated station and date": int(t.duplicated(["station_id", "date"]).sum()),
        "same date and four core readings at different stations":
            int(readings.duplicated(["date", *CORE_FEATURES], keep=False).sum())})


def outliers(t):
    """Compare exceedance inside and outside the usual 1.5 x IQR rule."""
    rows = []
    for c in LABELS:
        x = t[c] if c in LINEAR else np.log10(t[c].where(t[c] > 0))
        q1, q3 = x.quantile([.25, .75])
        low, high = x < q1 - 1.5 * (q3 - q1), x > q3 + 1.5 * (q3 - q1)
        rows.append({"parameter": c, "low_n": low.sum(), "low_rate": t.loc[low, "exceeds_410"].mean(),
                     "high_n": high.sum(), "high_rate": t.loc[high, "exceeds_410"].mean()})
    return pd.DataFrame(rows).set_index("parameter").round(3)


def missing_vs_target(t):
    """Is a parameter missing at random with respect to the target?"""
    return pd.DataFrame([{"parameter": c, "rate_when_present": t.loc[t[c].notna(), "exceeds_410"].mean(),
                          "rate_when_missing": t.loc[t[c].isna(), "exceeds_410"].mean(),
                          "n_missing": t[c].isna().sum()} for c in LABELS]).set_index("parameter").round(3)


def station_similarity(t):
    """Intraclass correlation: share of variance in log E. coli lying between stations."""
    y = np.log10(t["ecoli"].clip(lower=1))
    g = y.groupby(t["station_id"])
    n, k, N = g.size(), g.ngroups, len(y)
    ms_between = (n * (g.mean() - y.mean()) ** 2).sum() / (k - 1)
    ms_within = ((y - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)


def monthly_rate(t, repeats=500, seed=42):
    """Monthly exceedance rate with a 95% interval that resamples whole stations."""
    month = t["date"].dt.month
    hits = t.pivot_table(index="station_id", columns=month, values="exceeds_410", aggfunc="sum",
                         fill_value=0).to_numpy()
    size = t.pivot_table(index="station_id", columns=month, values="exceeds_410", aggfunc="size",
                         fill_value=0).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(hits), (repeats, len(hits)))
    boot = np.array([hits[d].sum(0) / size[d].sum(0) for d in draws])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"rate": hits.sum(0) / size.sum(0), "low": low, "high": high},
                        index=pd.RangeIndex(1, 13, name="month"))


def rate_by_decile(t, column):
    d = t.dropna(subset=[column])
    bins = pd.qcut(d[column], 10, duplicates="drop")
    return d.groupby(bins, observed=True).agg(x=(column, "median"), rate=("exceeds_410", "mean"),
                                              n=("exceeds_410", "size"))


# ---------- figures ----------

def plot_missing(va, ind):
    share = pd.DataFrame({"Virginia": va[list(LABELS)].isna().mean(),
                          "Indiana": ind[list(LABELS)].isna().mean()}).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(share))
    for offset, state, color in ((0.19, "Virginia", BLUE), (-0.19, "Indiana", ORANGE)):
        bars = ax.barh(y + offset, share[state], height=0.34, color=color, label=state)
        ax.bar_label(bars, [f"{v:.0%}" for v in share[state]], padding=3, color=MUTED, fontsize=8)
    ax.set_yticks(y, [LABELS[c] for c in share.index])
    ax.set_xlim(0, 1.08)
    percent_axis(ax.xaxis)
    ax.grid(axis="y", visible=False)
    ax.set(title="Share of station-days missing each parameter, 2021–2024")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, -0.2), ncols=2)
    return fig


def plot_target(va, ind):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 5, 41)
    for t, name, color in ((va, "Virginia", BLUE), (ind, "Indiana", ORANGE)):
        x = np.log10(t["ecoli"].clip(lower=1))
        ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", lw=2, color=color,
                label=f"{name} ({t['exceeds_410'].mean():.0%} above 410)")
    ax.axvline(np.log10(ECOLI_THRESHOLD), color=INK, lw=1, ls="--")
    ax.text(np.log10(ECOLI_THRESHOLD) + .04, ax.get_ylim()[1] * .96, "410", va="top")
    ax.set_xticks(range(6), ["1", "10", "100", "1,000", "10,000", "100,000"])
    percent_axis(ax.yaxis)
    ax.set(title="Distribution of E. coli results", xlabel="E. coli per 100 mL (log scale)",
           ylabel="Share of station-days")
    ax.legend(loc="upper right")
    return fig


def plot_distributions(va, ind):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.4))
    for ax, c in zip(axes.flat, LABELS):
        series = [t[c].dropna() if c in LINEAR else t.loc[t[c] > 0, c] for t in (va, ind)]
        both = pd.concat(series)
        lo, hi = both.quantile([.001, .999])
        bins = np.linspace(lo, hi, 31) if c in LINEAR else np.geomspace(lo, hi, 31)
        for x, color, name in zip(series, (BLUE, ORANGE), ("Virginia", "Indiana")):
            if len(x):
                ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", lw=1.8,
                        color=color, label=name)
        if c not in LINEAR:
            ax.set_xscale("log")
        percent_axis(ax.yaxis)
        ax.set_title(LABELS[c], fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.suptitle("Parameter distributions (share of readings; Indiana reports no hardness)",
                 x=0.01, ha="left")
    return fig


def plot_monthly(va, ind):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for t, name, color in ((va, "Virginia", BLUE), (ind, "Indiana", ORANGE)):
        m = monthly_rate(t)
        ax.fill_between(m.index, m["low"], m["high"], color=color, alpha=.15, lw=0)
        ax.plot(m.index, m["rate"], color=color, lw=2, label=name)
        ax.text(12.15, m["rate"].iloc[-1], name, va="center")
    ax.set_xticks(range(1, 13), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.set_ylim(0)
    ax.set_xlim(1, 13)
    percent_axis(ax.yaxis)
    ax.set(title="Share of samples above 410, by month (band: 95% interval over stations)")
    return fig


def plot_relationships(va, ind):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.4), sharey=True)
    for ax, c in zip(axes.flat, LABELS):
        for t, color, name in ((va, BLUE, "Virginia"), (ind, ORANGE, "Indiana")):
            if t[c].notna().sum() > 500:
                d = rate_by_decile(t, c)
                ax.plot(d["x"], d["rate"], color=color, lw=2, marker="o", ms=5, mec="white",
                        label=name)
        if c not in LINEAR:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(LABELS[c], fontsize=10)
        ax.set_ylim(0, 0.8)
        percent_axis(ax.yaxis)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.suptitle("Share of samples above 410 across tenths of each parameter", x=0.01, ha="left")
    return fig


def correlations(t):
    return t[["ecoli", *LABELS]].corr(method="spearman", min_periods=200)


def plot_correlation(t, state="Virginia"):
    r = correlations(t).rename(index={"ecoli": "E. coli", **LABELS},
                               columns={"ecoli": "E. coli", **LABELS})
    fig, ax = plt.subplots(figsize=(8.6, 7))
    sns.heatmap(r, mask=np.triu(np.ones_like(r, bool)), cmap=DIVERGING, vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 8, "color": INK}, linewidths=2, linecolor="white",
                cbar_kws={"label": "Spearman correlation", "shrink": .6}, ax=ax)
    ax.grid(False)
    ax.set(title=f"Rank correlations, {state} (each pair uses rows where both were measured)")
    return fig


def plot_map(t, state="Virginia", min_visits=5):
    s = t.groupby("station_id").agg(lon=("longitude", "first"), lat=("latitude", "first"),
                                    rate=("exceeds_410", "mean"), n=("exceeds_410", "size"))
    s = s[s["n"] >= min_visits].sort_values("rate")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    points = ax.scatter(s["lon"], s["lat"], c=s["rate"], cmap=SEQUENTIAL, vmin=0, vmax=.6, s=26,
                        ec="white", lw=.5)
    bar = fig.colorbar(points, ax=ax, shrink=.7, extend="max", label="Samples above 410")
    percent_axis(bar.ax.yaxis)
    ax.set_aspect(1 / np.cos(np.radians(s["lat"].mean())))
    ax.set(title=f"{state}: {len(s):,} stations with at least {min_visits} visits",
           xlabel="Longitude", ylabel="Latitude")
    return fig


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    va, ind = load_analysis("virginia"), load_analysis("indiana")
    figures = {
        "01_missing_values": plot_missing(va, ind), "02_target_distribution": plot_target(va, ind),
        "03_parameter_distributions": plot_distributions(va, ind),
        "04_monthly_exceedance": plot_monthly(va, ind),
        "05_parameter_relationships": plot_relationships(va, ind),
        "06_correlation_virginia": plot_correlation(va), "07_station_map_virginia": plot_map(va)}
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png")
        plt.close(fig)
    print(len(figures), "figures written")


if __name__ == "__main__":
    main()
