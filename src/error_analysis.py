"""Where the locked final model goes wrong. Describes results; changes nothing.

Usage:  python -m src.error_analysis
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda import BLUE, FIGURES, INK, MUTED, ORANGE, percent_axis
from src.evaluate import weighted_pr_auc
from src.feature_engineering import SEED, load_splits
from src.final_model import CHOICE, alert_metrics
from src.train import RESULTS, RUNS

SOURCES = {"Development (held out)": "final_held_out_{}", "Virginia 2025": "final_test_2025_{}",
           "Indiana": "final_test_indiana_{}"}
COLORS = {"Development (held out)": MUTED, "Virginia 2025": BLUE, "Indiana": ORANGE}
LEVELS = {"Up to 100": (-1, 100), "100 to 320": (100, 320), "320 to 410": (320, 410),
          "410 to 600": (410, 600), "600 to 2,000": (600, 2000), "Above 2,000": (2000, np.inf)}


def load(model="final"):
    threshold = json.loads(CHOICE.read_text())[model]["threshold"]
    out = {k: pd.read_parquet(RUNS / f"{f.format(model)}.parquet") for k, f in SOURCES.items()}
    if "turbidity_ntu" not in out["Development (held out)"] and model != "core":
        dev = load_splits("turbidity")["development"][["station_id", "date", "turbidity_ntu"]]
        out["Development (held out)"] = out["Development (held out)"].merge(
            dev, on=["station_id", "date"], validate="one_to_one")
    return {k: t.assign(alert=t["score"] >= threshold) for k, t in out.items()}, threshold


def alerts_by_level(tables):
    """Share of samples raising an alert, by the E. coli result that came back."""
    return pd.DataFrame({(s, k): {"samples": len(d), "alert_share": d["alert"].mean()}
                         for s, t in tables.items() for k, (a, b) in LEVELS.items()
                         for d in [t[(t["ecoli"] > a) & (t["ecoli"] <= b)]]}).T.round(3)


def by_group(tables, key, threshold):
    rows = []
    for s, t in tables.items():
        for g, d in t.groupby(key(t), observed=True):
            y = d["exceeds_410"].to_numpy()
            m = alert_metrics(y, d["score"].to_numpy(), threshold) if y.any() else {}
            rows.append({"data": s, "group": g, "rows": len(d), "rate": y.mean(),
                         **{k: m.get(k, np.nan) for k in ("recall", "precision", "alert_share")}})
    return pd.DataFrame(rows).set_index(["data", "group"]).round(3)


def season(t):
    return t["date"].dt.month.map(lambda m: ["Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov"][m % 12 // 3])


def turbidity_band(t):
    return pd.cut(t["turbidity_ntu"], [-1, 3, 6, 12, 30, np.inf],
                  labels=["up to 3", "3 to 6", "6 to 12", "12 to 30", "above 30"])


def gain_over_turbidity(repeats=2000):
    """Paired difference in PR-AUC between the final model and turbidity alone."""
    rows, rng = [], np.random.default_rng(SEED)
    for s in ("Virginia 2025", "Indiana"):
        a, b = (pd.read_parquet(RUNS / f"{SOURCES[s].format(m)}.parquet")
                for m in ("final", "turbidity_only"))
        assert a[["station_id", "date"]].equals(b[["station_id", "date"]])
        codes, st = pd.factorize(a["station_id"])
        w = np.vstack([np.ones(len(a)), rng.multinomial(len(st), np.full(len(st), 1 / len(st)),
                                                        repeats)[:, codes]])
        y = a["exceeds_410"].to_numpy()
        d = weighted_pr_auc(y, a["score"].to_numpy(), w) - weighted_pr_auc(y, b["score"].to_numpy(), w)
        rows.append({"data": s, "gain": d[0], "low": np.percentile(d[1:], 2.5),
                     "high": np.percentile(d[1:], 97.5)})
    return pd.DataFrame(rows).set_index("data").round(3)


def calibration(t, bins=10):
    g = t.groupby(pd.qcut(t["score"], bins, duplicates="drop"), observed=True)
    return g.agg(predicted=("score", "mean"), observed=("exceeds_410", "mean"))


def pr_curve(t):
    y = t.sort_values("score", ascending=False)["exceeds_410"].to_numpy()
    hits = np.cumsum(y)
    return hits / hits[-1], hits / np.arange(1, len(y) + 1)


def plot_performance(tables, threshold):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for s, t in tables.items():
        recall, precision = pr_curve(t)
        a.plot(recall[20:], precision[20:], color=COLORS[s], lw=2, label=s)
        m = alert_metrics(t["exceeds_410"].to_numpy(), t["score"].to_numpy(), threshold)
        a.scatter(m["recall"], m["precision"], s=70, color=COLORS[s], ec="white", lw=1.5, zorder=4)
        c = calibration(t)
        b.plot(c["predicted"], c["observed"], color=COLORS[s], lw=2, marker="o", ms=6, mec="white")
    b.plot([0, 1], [0, 1], color=INK, lw=1, ls=":")
    b.text(.80, .74, "perfect\ncalibration", color=MUTED, fontsize=8)
    a.set(title="Precision and recall (dots: locked alert threshold)", xlabel="Recall: exceedances caught",
          ylabel="Precision: alerts that were right", xlim=(0, 1), ylim=(0, 1.02))
    b.set(title="Calibration", xlabel="Predicted probability", ylabel="Observed share above 410",
          xlim=(0, 1), ylim=(0, 1.02))
    for ax in (a, b):
        percent_axis(ax.xaxis)
        percent_axis(ax.yaxis)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def plot_alerts_by_level(levels):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(LEVELS))
    for i, s in enumerate(("Virginia 2025", "Indiana")):
        bars = ax.bar(x + (i - .5) * .36, levels.loc[s, "alert_share"], width=.33, color=COLORS[s], label=s)
        ax.bar_label(bars, [f"{v:.0%}" for v in levels.loc[s, "alert_share"]], padding=2, color=MUTED,
                     fontsize=8)
    ax.axvline(2.5, color=INK, lw=1, ls="--")
    ax.text(2.45, 1.04, "should not alert", ha="right", color=MUTED, fontsize=9)
    ax.text(2.55, 1.04, "should alert", color=MUTED, fontsize=9)
    ax.set_xticks(x, LEVELS)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, .2))
    percent_axis(ax.yaxis)
    ax.grid(axis="x", visible=False)
    ax.set(title="Share of samples raising an alert, by laboratory result", xlabel="E. coli per 100 mL")
    ax.legend(loc="upper left", bbox_to_anchor=(0, .93))
    return fig


def plot_confusion(tables, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, s in zip(axes, ("Virginia 2025", "Indiana")):
        m = alert_metrics(tables[s]["exceeds_410"].to_numpy(), tables[s]["score"].to_numpy(), threshold)
        cells = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        share = cells / cells.sum(1, keepdims=True)
        ax.imshow(share, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#f4f8fe", "#8fbdf0"]), vmin=0, vmax=1)
        names = [["Correct: no alert", "False alarm"], ["Missed exceedance", "Caught exceedance"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{names[i][j]}\n{cells[i, j]:,.0f}  ({share[i, j]:.0%})", ha="center",
                        va="center", color=INK)
        ax.set_xticks([0, 1], ["No alert", "Alert"])
        ax.set_yticks([0, 1], ["410 or below", "Above 410"])
        ax.grid(False)
        ax.set(title=f"{s} ({cells.sum():,.0f} samples)")
    return fig


def main():
    tables, threshold = load()
    levels = alerts_by_level(tables)
    out = {"errors_by_ecoli_level": levels, "errors_by_season": by_group(tables, season, threshold),
           "errors_by_turbidity": by_group(tables, turbidity_band, threshold),
           "test_gain_over_turbidity": gain_over_turbidity()}
    for name, table in out.items():
        table.to_csv(RESULTS / f"{name}.csv")
        print(f"\n{name}\n{table.to_string()}")
    for name, fig in {"09_final_performance": plot_performance(tables, threshold),
                      "10_final_confusion": plot_confusion(tables, threshold),
                      "11_alerts_by_ecoli_level": plot_alerts_by_level(levels)}.items():
        fig.savefig(FIGURES / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
