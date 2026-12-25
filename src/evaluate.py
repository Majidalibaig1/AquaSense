"""Summaries and figures for model results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda import BLUE, FIGURES, INK, MUTED
from src.feature_engineering import SEED
from src.train import RESULTS, RUNS

TITLES = {"core": "Core readings", "turbidity": "Core readings + turbidity"}


# Strongest simple baseline for each feature set.
REFERENCES = {"core": "Season only|baseline", "turbidity": "Turbidity only|baseline"}


def load_metrics():
    return pd.read_csv(RESULTS / "cv_fold_metrics.csv")


def summarise(metrics):
    """Mean and spread over 12 folds, each with unseen stations and an unseen year."""
    out = metrics.groupby(["features", "variant", "model"])[["pr_auc", "roc_auc"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.sort_values(["features", "pr_auc_mean"], ascending=[True, False]).round(3)


def tuning_gain(metrics):
    """Fold-by-fold change in precision-recall AUC from tuning."""
    wide = metrics.pivot_table(index=["features", "model", "fold"], columns="variant", values="pr_auc")
    gain = (wide["tuned"] - wide["default"]).dropna()
    return gain.groupby(["features", "model"]).agg(
        mean_gain="mean", worst_fold="min", folds_improved=lambda g: int((g > 0).sum())).round(3)


def weighted_pr_auc(y, score, weights):
    """Average precision for many weight vectors at once (rows of weights)."""
    order = np.argsort(-score, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(score[order])), len(score) - 1)  # tied scores move together
    w = weights[:, order]
    hits, total = np.cumsum(w * y[order], 1)[:, ends], np.cumsum(w, 1)[:, ends]
    precision = np.divide(hits, total, out=np.zeros_like(hits, dtype=float), where=total > 0)
    return (np.diff(hits, axis=1, prepend=0) * precision).sum(1) / hits[:, -1]


def compare_to_reference(feature_set, reference, **options):
    """Gains of the tuned models over a baseline, from saved held-out predictions."""
    t = pd.read_parquet(RUNS / f"held_out_{feature_set}.parquet")
    names = [c for c in t if c.endswith("|tuned") or c == "Logistic regression|default"]
    return gain_table(t, reference, names, **options)


def gain_table(t, reference, names, repeats=2000, seed=SEED):
    """Mean fold gain in precision-recall AUC over a reference column of held-out scores.

    Intervals resample whole stations. They do not cover year-to-year variation, which four years
    are too few to estimate; folds_won gives a rough view of that.
    """
    rng = np.random.default_rng(seed)
    gains = []  # fold x model x (observed, then repeats)
    for _, d in t.groupby("fold"):
        codes, stations = pd.factorize(d["station_id"])
        n = len(stations)
        draws = rng.multinomial(n, np.full(n, 1 / n), repeats)
        weights = np.vstack([np.ones(len(d)), draws[:, codes]])
        y = d["exceeds_410"].to_numpy()
        base = weighted_pr_auc(y, d[reference].to_numpy(), weights)
        gains.append([weighted_pr_auc(y, d[c].to_numpy(), weights) - base for c in names])
    gains = np.array(gains)
    observed, boot = gains[:, :, 0], gains[:, :, 1:].mean(0).T
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"gain": observed.mean(0), "low": low, "high": high,
                        "folds_won": (observed > 0).sum(0)}, index=[n.replace("|", ", ") for n in names])
    return out.sort_values("gain", ascending=False).round(3)


def plot_cv_comparison(metrics):
    """Dots are folds, bars are means. Hollow marks show default settings."""
    sets = list(TITLES)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, s in zip(axes, sets):
        d = metrics[metrics["features"] == s]
        order = d[d["variant"] == "tuned"].groupby("model")["pr_auc"].mean().sort_values().index
        base = d[d["variant"] == "baseline"].groupby("model")["pr_auc"].mean().sort_values()
        for y, name in enumerate(order):
            for variant, dy, face in (("tuned", .14, BLUE), ("default", -.18, "white")):
                v = d[(d["model"] == name) & (d["variant"] == variant)]["pr_auc"]
                ax.scatter(v, np.full(len(v), y + dy), s=16, color=BLUE, alpha=.35, lw=0)
                ax.scatter(v.mean(), y + dy, s=64, facecolor=face, edgecolor=BLUE, lw=1.8, zorder=3,
                           label=variant.title() + " settings (mean)" if y == 0 else None)
        for i, (name, value) in enumerate(base.items()):
            ax.axvline(value, color=MUTED, lw=1, ls=":")
            ax.text(value, len(order) - .35 + .32 * (i % 3), f" {name}: {value:.2f}", fontsize=8,
                    color=MUTED)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-.6, len(order) + .6)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set(title=TITLES[s], xlabel="Precision-recall AUC, new stations and new year", xlim=(0, .8))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def main():
    metrics = load_metrics()
    fig = plot_cv_comparison(metrics)
    fig.savefig(FIGURES / "08_model_comparison_cv.png")
    print(summarise(metrics).to_string())
    print(tuning_gain(metrics).to_string())
    for feature_set, reference in REFERENCES.items():
        table = compare_to_reference(feature_set, reference)
        table.to_csv(RESULTS / f"gain_over_baseline_{feature_set}.csv", index_label="model")
        print(f"\n{feature_set}: gain over {reference}\n{table.to_string()}")


if __name__ == "__main__":
    main()
