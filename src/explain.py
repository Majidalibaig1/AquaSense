"""Explain the locked final model: permutation importance, retraining, SHAP and stability.

Usage:  python -m src.explain
These methods describe the model. They do not show what causes contamination.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.eda import BLUE, DIVERGING, FIGURES, INK, MUTED, ORANGE, percent_axis
from src.evaluate import weighted_pr_auc
from src.experiments import LR, RF
from src.feature_engineering import FEATURE_SETS, SEASON, SEED, load_splits, make_pipeline
from src.final_model import MODELS_DIR
from src.train import RESULTS, outer_folds

INPUTS = FEATURE_SETS["turbidity"]
# Season is one idea stored in two columns. Temperature, season and oxygen move together.
GROUPS = {"Turbidity": ["turbidity_ntu"], "Conductance": ["conductance_uscm"], "pH": ["ph"],
          "Dissolved oxygen": ["dissolved_oxygen_mgl"], "Temperature": ["temperature_c"],
          "Season": SEASON}
JOINT = "Temperature + season + oxygen"
ALL_GROUPS = {**GROUPS, JOINT: ["temperature_c", "dissolved_oxygen_mgl", *SEASON]}
# Model column -> group. Percent saturation is counted with oxygen, though it also uses temperature.
MODEL_COLUMN_GROUP = {**{c: g for g, cs in GROUPS.items() for c in cs},
                      "oxygen_percent": "Dissolved oxygen"}


def pr_auc(y, s):
    return weighted_pr_auc(np.asarray(y), np.asarray(s), np.ones((1, len(y))))[0]


def permutation_drops(model, X, y, repeats=10, seed=SEED):
    """Loss of PR-AUC when a group of raw inputs is shuffled between rows."""
    rng, base, out = np.random.default_rng(seed), pr_auc(y, model.predict_proba(X)[:, 1]), {}
    for name, columns in ALL_GROUPS.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
            drops.append(base - pr_auc(y, model.predict_proba(shuffled)[:, 1]))
        out[name] = np.mean(drops)
    return out


def fold_job(kind, train, test, dev):
    """One fold: permutation drops, drops after refitting without a group, and coefficients."""
    model = make_pipeline({"LR": LR, "RF": RF}[kind], "turbidity")
    X, y = dev[INPUTS], dev["exceeds_410"].to_numpy()
    model.fit(X.iloc[train], y[train])
    rows = [{"model": kind, "method": "shuffled", "group": g, "drop": d}
            for g, d in permutation_drops(model, X.iloc[test], y[test]).items()]
    coefficients = None
    if kind == "LR":
        names = model[:-1].get_feature_names_out()
        coefficients = dict(zip(names, model[-1].coef_[0]))
        base = pr_auc(y[test], model.predict_proba(X.iloc[test])[:, 1])
        for g, columns in ALL_GROUPS.items():
            flat = X.assign(**{c: X[c].iloc[train].median() for c in columns})  # carries no information
            refit = make_pipeline(LR, "turbidity").fit(flat.iloc[train], y[train])
            rows.append({"model": kind, "method": "refitted without", "group": g,
                         "drop": base - pr_auc(y[test], refit.predict_proba(flat.iloc[test])[:, 1])})
    return rows, coefficients


def fold_importance(dev):
    jobs = [(k, *f, dev) for k in ("LR", "RF") for f in outer_folds(dev)]
    with joblib.parallel_config("loky", inner_max_num_threads=1):
        results = joblib.Parallel(2)(joblib.delayed(fold_job)(*j) for j in jobs)
    drops = pd.DataFrame([r for rows, _ in results for r in rows])
    table = drops.groupby(["model", "method", "group"])["drop"].agg(["mean", "std", "min", "max"])
    coefficients = pd.DataFrame([c for _, c in results if c])
    stability = pd.DataFrame({"mean": coefficients.mean(), "lowest": coefficients.min(),
                              "highest": coefficients.max(),
                              "same_sign_folds": np.sign(coefficients).eq(
                                  np.sign(coefficients.mean())).sum()})
    return table.round(4), stability.round(3)


class Explainer:
    """SHAP values, in log-odds, for the final logistic regression, summed by input group."""

    def __init__(self, model=None, background=None):
        self.model = model if model is not None else joblib.load(MODELS_DIR / "final.joblib")
        if background is None:
            background = load_splits("turbidity")["development"]
        prepared = self.model[:-1].transform(background[INPUTS])
        # Use every background row; the default subsamples and shifts the values.
        masker = shap.maskers.Independent(prepared, max_samples=len(prepared))
        self.shap = shap.LinearExplainer(self.model[-1], masker)
        self.base = float(np.ravel(self.shap.expected_value)[0])

    def columns(self, X):
        prepared = self.model[:-1].transform(X[INPUTS])
        return pd.DataFrame(self.shap(prepared).values, columns=prepared.columns, index=X.index)

    def groups(self, X):
        values = self.columns(X)
        return values.T.groupby(values.columns.map(MODEL_COLUMN_GROUP)).sum().T[list(GROUPS)]


def subset_importance(explainer, tables):
    """Mean size of each group's push on the prediction, in subsets of the data."""
    rows = {}
    for name, t in tables.items():
        v = explainer.groups(t)
        rows[name] = v.abs().mean()
        rows[name][JOINT] = v[["Temperature", "Season", "Dissolved oxygen"]].sum(axis=1).abs().mean()
    return pd.DataFrame(rows).T.round(3)


def subset_permutation(model, tables):
    return pd.DataFrame({k: permutation_drops(model, t[INPUTS], t["exceeds_410"].to_numpy())
                         for k, t in tables.items()}).T.round(3)


def make_subsets(splits):
    dev, year, indiana = (splits[k] for k in ("development", "test_2025", "test_indiana"))
    out = {f"Virginia {y}": d for y, d in dev.groupby(dev["date"].dt.year)}
    out["Virginia 2025"] = year
    va = pd.concat([dev, year], ignore_index=True)
    season = va["date"].dt.month.map(lambda m: ["winter", "spring", "summer", "autumn"][m % 12 // 3])
    out.update({f"Virginia, {s}": va[season == s] for s in ("winter", "spring", "summer", "autumn")})
    out["Indiana"] = indiana
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def pick_examples(t):
    """Fixed rules, so examples are not hand-picked: see the titles."""
    hit, high = t["exceeds_410"].eq(1), t["alert"]
    caught, missed, false = t[hit & high], t[hit & ~high], t[~hit & high]
    middle = (caught["score"] - caught["score"].median()).abs().idxmin()
    return {"Caught (middle score)": middle, "Missed (highest E. coli)": missed["ecoli"].idxmax(),
            "False alarm (highest score)": false["score"].idxmax()}


# ---------- figures ----------

def plot_importance(table):
    order = [*GROUPS, JOINT][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for i, (kind, method, label, color, dy) in enumerate((
            ("LR", "shuffled", "Logistic regression", BLUE, .15),
            ("RF", "shuffled", "Random forest", ORANGE, -.15))):
        d = table.loc[(kind, method)].loc[order]
        axes[0].barh(np.arange(len(order)) + dy, d["mean"], height=.27, color=color, label=label)
    d = table.loc[("LR", "refitted without")].loc[order]
    axes[1].barh(range(len(order)), d["mean"], height=.4, color=BLUE)
    for ax, title in zip(axes, ("Input shuffled (both models)", "Input removed, model refitted")):
        ax.set_yticks(range(len(order)), order)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(title=title, xlabel="Loss of precision-recall AUC", xlim=(-.02, .5))
    axes[0].legend(loc="center right")
    for y, v in enumerate(d["mean"]):
        axes[1].text(max(v, 0) + .006, y, f"{v:.3f}", va="center", color=MUTED, fontsize=8)
    return fig


def plot_shap(values, t, seed=SEED):
    """One dot per sample. Color shows whether the reading was low or high."""
    joint = values[["Temperature", "Season", "Dissolved oxygen"]].sum(axis=1)
    order = [JOINT, *values.abs().mean().sort_values().index]
    values = values.assign(**{JOINT: joint})
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for y, g in enumerate(order):
        x = values[g].to_numpy()
        bins = np.digitize(x, np.linspace(values.min().min(), values.max().max(), 80))
        density = np.bincount(bins, minlength=82)[bins]
        jitter = rng.uniform(-1, 1, len(x)) * .38 * density / density.max()
        if g in ("Season", JOINT):  # no single low-to-high reading to color by
            ax.scatter(x, y + jitter, color=MUTED, s=9, lw=0, alpha=.6)
        else:
            color = t[GROUPS[g][0]].rank(pct=True).fillna(.5)
            dots = ax.scatter(x, y + jitter, c=color, cmap=DIVERGING, vmin=0, vmax=1, s=9, lw=0)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axhline(.5, color=INK, lw=1, ls=":")
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    bar = fig.colorbar(dots, ax=ax, shrink=.6, ticks=[0, 1], label="Reading (gray rows: not ranked)")
    bar.ax.set_yticklabels(["Low", "High"])
    ax.set(title="What pushed each Virginia 2025 prediction up or down",
           xlabel="SHAP value (change in log-odds of exceeding 410)")
    return fig


def typical_months(dev):
    """Median readings per season: realistic combinations, not one input moved alone."""
    season = dev["date"].dt.month.map({1: "January", 4: "April", 7: "July", 10: "October"})
    return dev.groupby(season)[INPUTS].median().loc[["January", "April", "July", "October"]]


def plot_turbidity_effect(model, dev, threshold):
    grid = np.geomspace(.5, 200, 120)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = {"January": BLUE, "April": "#00b894", "July": ORANGE, "October": "#6a4ce2"}
    for name, row in typical_months(dev).iterrows():
        X = pd.DataFrame([row] * len(grid)).assign(turbidity_ntu=grid)
        ax.plot(grid, model.predict_proba(X[INPUTS])[:, 1], color=colors[name], lw=2, label=name)
    ax.axhline(threshold, color=INK, lw=1, ls="--")
    ax.text(.52, threshold + .015, f"alert threshold ({threshold:.0%})", fontsize=9, color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    percent_axis(ax.yaxis)
    ax.set(title="Predicted probability as turbidity rises, other readings typical for the month",
           xlabel="Turbidity (NTU, log scale)", ylabel="Probability of exceeding 410", ylim=(0, 1))
    ax.legend(loc="upper left", bbox_to_anchor=(0, .92))
    return fig


def plot_examples(explainer, t, examples):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True, sharey=True)
    for ax, (title, i) in zip(axes, examples.items()):
        v = explainer.groups(t.loc[[i]]).iloc[0][::-1]
        ax.barh(range(len(v)), v, color=[ORANGE if x > 0 else BLUE for x in v], height=.55)
        ax.axvline(0, color=MUTED, lw=1)
        r = t.loc[i]
        ax.set_yticks(range(len(v)), v.index)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}\nE. coli {r['ecoli']:,.0f}, turbidity {r['turbidity_ntu']:.1f}, "
                     f"predicted {r['score']:.0%}", fontsize=10)
        ax.set_xlabel("SHAP value: blue lowers, orange raises")
    return fig


def main():
    import json

    from src.error_analysis import load
    from src.final_model import CHOICE
    splits = load_splits("turbidity")
    dev = splits["development"]
    explainer = Explainer(background=dev)
    threshold = json.loads(CHOICE.read_text())["final"]["threshold"]
    table, stability = fold_importance(dev)
    subsets = make_subsets(splits)
    year = load()[0]["Virginia 2025"].reset_index(drop=True)
    examples = pick_examples(year)
    typical = typical_months(dev)
    doubling = pd.DataFrame({m: explainer.model.predict_proba(typical.assign(turbidity_ntu=v)[INPUTS])[:, 1]
                             for m, v in (("turbidity 5", 5), ("turbidity 10", 10), ("turbidity 40", 40))},
                            index=typical.index).round(3)
    out = {"importance_folds": table, "coefficient_stability": stability,
           "shap_by_subset": subset_importance(explainer, subsets),
           "permutation_by_subset": subset_permutation(explainer.model, subsets),
           "turbidity_effect": doubling}
    for name, frame in out.items():
        frame.to_csv(RESULTS / f"{name}.csv")
        print(f"\n{name}\n{frame.to_string()}")
    print(year.loc[list(examples.values()), ["station_id", "date", "ecoli", "score", *INPUTS]].T)
    for name, fig in {"12_importance": plot_importance(table),
                      "13_shap_summary": plot_shap(explainer.groups(year), year),
                      "14_turbidity_effect": plot_turbidity_effect(explainer.model, dev, threshold),
                      "15_example_explanations": plot_examples(explainer, year, examples)}.items():
        fig.savefig(FIGURES / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
