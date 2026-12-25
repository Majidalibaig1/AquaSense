"""Train baselines and six classifiers with nested cross-validation over stations and years.

Usage:  python -m src.train [--workers 2]

Every outer test fold holds stations and a year that training never saw (4 years x 3 station
groups). Tuning uses inner folds built the same way from the outer training part only, so no score
comes from data used to choose settings. Test years and Indiana are never loaded into a fit.
Each finished job is cached in models/runs, so the script can be stopped and rerun.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import ROOT
from src.feature_engineering import (SEASON, SEED, load_splits, make_pipeline, station_year_folds, xy)

RUNS = ROOT / "models" / "runs"
RESULTS = ROOT / "reports" / "results"
SETS = ["core", "turbidity"]
OUTER = 12  # 4 years x 3 station groups

MODELS = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Decision tree": DecisionTreeClassifier(random_state=SEED),
    "Random forest": RandomForestClassifier(random_state=SEED),
    "SVM": SVC(),
    "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
    "KNN": KNeighborsClassifier(),
}
# (number of settings tried, ranges). Kept small: this must run on a two-core laptop.
SEARCH = {
    "Logistic regression": (8, {"alpha": loguniform(1e-2, 1e3)}),
    "Decision tree": (15, {"max_depth": randint(3, 13), "min_samples_leaf": randint(5, 200)}),
    "Random forest": (8, {"max_features": [1, 2, 3, 4], "min_samples_leaf": randint(1, 40)}),
    "SVM": (8, {"C": loguniform(0.1, 10), "gamma": loguniform(0.01, 1)}),
    "Gradient boosting": (15, {"learning_rate": loguniform(0.02, 0.2), "max_iter": randint(50, 400),
                               "max_leaf_nodes": randint(4, 32), "min_samples_leaf": randint(20, 200),
                               "l2_regularization": loguniform(1e-3, 10)}),
    "KNN": (10, {"n_neighbors": randint(5, 200), "weights": ["uniform", "distance"]}),
}
FINAL_SETTINGS = {"Random forest": {"model__n_estimators": 300}}  # tuned with 100 trees


def outer_folds(dev):
    return station_year_folds(dev["exceeds_410"], dev["station_id"], dev["date"].dt.year)


def baselines(feature_set):
    def on(columns):
        prepare = make_pipeline(None, feature_set, oxygen_percent=False)[0]
        keep = ColumnTransformer([("keep", "passthrough", columns)])
        return Pipeline([("prepare", prepare), ("keep", keep), ("model", LogisticRegression())])
    out = {"Class share only": make_pipeline(DummyClassifier(), feature_set),
           "Season only": on(SEASON)}
    if feature_set == "turbidity":
        out["Turbidity only"] = on(["turbidity_ntu"])
    return out


def scores(model, X):
    """Higher means more likely to exceed 410. SVM margins are not probabilities."""
    return (model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba")
            else model.decision_function(X))


def tune(name, feature_set, X, y, stations, years):
    """Pick settings by precision-recall AUC on inner folds, then refit on all of X."""
    n_iter, space = SEARCH[name]
    keep = np.ones(len(X), bool)
    if name == "SVM":  # cost grows faster than the data; tune on a third of the stations
        shuffled = np.random.default_rng(SEED).permutation(np.unique(stations))
        keep = stations.isin(shuffled[: len(shuffled) // 3]).to_numpy()
    inner = station_year_folds(y[keep], stations[keep], years[keep], paired=True)
    search = RandomizedSearchCV(
        make_pipeline(MODELS[name], feature_set), {f"model__{k}": v for k, v in space.items()},
        n_iter=n_iter, scoring="average_precision", cv=inner, random_state=SEED,
        refit=False, error_score="raise")
    search.fit(X[keep], y[keep])
    best = {**search.best_params_, **FINAL_SETTINGS.get(name, {})}
    return make_pipeline(MODELS[name], feature_set).set_params(**best).fit(X, y), best


def run_job(feature_set, name, variant, fold):
    """Fit one model on one outer training part and score the held-out stations."""
    path = RUNS / f"{feature_set}__{name.replace(' ', '_')}__{variant}__{fold}.joblib"
    if path.exists():
        return
    dev = load_splits(feature_set)["development"]
    X, y, stations = xy(dev, feature_set)
    train, test = outer_folds(dev)[fold]
    X_train, y_train, params = X.iloc[train], y.iloc[train], {}
    if variant == "tuned":
        model, params = tune(name, feature_set, X_train, y_train, stations.iloc[train],
                             dev["date"].dt.year.iloc[train])
    else:
        source = baselines(feature_set)[name] if variant == "baseline" else make_pipeline(
            MODELS[name], feature_set)
        model = source.fit(X_train, y_train)
    joblib.dump({"test": test, "score": scores(model, X.iloc[test]), "params": params}, path)
    print("done", path.stem, flush=True)


def all_jobs():
    for s in SETS:
        kinds = [(b, "baseline") for b in baselines(s)]
        kinds += [(m, v) for v in ("default", "tuned") for m in MODELS]
        yield from ((s, name, variant, f) for name, variant in kinds for f in range(OUTER))


def collect():
    """Combine cached jobs into fold metrics, held-out predictions and chosen settings."""
    metrics, predictions, settings = [], {}, []
    for s in SETS:
        dev = load_splits(s)["development"]
        y = dev["exceeds_410"].to_numpy()
        held_out = dev[["station_id", "date", "exceeds_410"]].copy()
        for (_, name, variant, fold) in [j for j in all_jobs() if j[0] == s]:
            r = joblib.load(RUNS / f"{s}__{name.replace(' ', '_')}__{variant}__{fold}.joblib")
            metrics.append({"features": s, "model": name, "variant": variant, "fold": fold + 1,
                            "pr_auc": average_precision_score(y[r["test"]], r["score"]),
                            "roc_auc": roc_auc_score(y[r["test"]], r["score"])})
            held_out.loc[r["test"], f"{name}|{variant}"] = r["score"]
            held_out.loc[r["test"], "fold"] = fold + 1
            if r["params"]:
                settings.append({"features": s, "model": name, "fold": fold + 1, "settings": json.dumps(
                    {k.removeprefix("model__"): round(v, 4) if isinstance(v, float) else
                     v if isinstance(v, str) else int(v) for k, v in r["params"].items()})})
        predictions[s] = held_out
    return pd.DataFrame(metrics), predictions, pd.DataFrame(settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with joblib.parallel_config("loky", inner_max_num_threads=1):
        joblib.Parallel(args.workers, batch_size=1)(joblib.delayed(run_job)(*j) for j in all_jobs())
    metrics, predictions, settings = collect()
    metrics.round(5).to_csv(RESULTS / "cv_fold_metrics.csv", index=False)
    settings.to_csv(RESULTS / "cv_chosen_settings.csv", index=False)
    for s, table in predictions.items():
        table.to_parquet(RUNS / f"held_out_{s}.parquet", index=False)
    print(metrics.groupby(["features", "variant", "model"])[["pr_auc", "roc_auc"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
