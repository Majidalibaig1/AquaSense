"""How much do scores drop when test stations, dates or years are new to the model?

Usage:  python -m src.leakage_check
Uses default gradient boosting because it is fast; the point is the gap, not the model.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT
from src.feature_engineering import (SEED, load_splits, make_pipeline,
                                     station_year_folds, xy)


def schemes(X, y, stations, years):
    """Every scheme is scored on the same 12 test sets and the same training size."""
    strict = station_year_folds(y, stations, years)
    rng = np.random.default_rng(SEED)
    out = {"New stations and new year": strict}
    for name in ("Random rows", "New stations, shared dates", "Known stations, new year"):
        folds = []
        for train, test in strict:
            allowed = np.ones(len(y), bool)
            allowed[test] = False
            if name.startswith("New stations"):
                allowed &= ~np.isin(stations, np.unique(stations[test]))
            if name.startswith("Known"):
                allowed &= years != years[test][0]
            folds.append((rng.choice(np.flatnonzero(allowed), len(train), replace=False), test))
        out[name] = folds
    return out


def score(feature_set, name, X, y, train, test):
    model = make_pipeline(HistGradientBoostingClassifier(random_state=SEED), feature_set)
    p = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])[:, 1]
    return {"features": feature_set, "scheme": name, "pr_auc": average_precision_score(y[test], p),
            "roc_auc": roc_auc_score(y[test], p), "rate": y[test].mean()}


def main():
    jobs = []
    for feature_set in ("core", "turbidity"):
        dev = load_splits(feature_set)["development"]
        X, y, stations = xy(dev, feature_set)
        y, stations, years = y.to_numpy(), stations.to_numpy(), dev["date"].dt.year.to_numpy()
        jobs += [joblib.delayed(score)(feature_set, name, X, y, *fold)
                 for name, folds in schemes(X, y, stations, years).items() for fold in folds]
    with joblib.parallel_config("loky", inner_max_num_threads=1):
        rows = joblib.Parallel(2)(jobs)
    out = pd.DataFrame(rows).groupby(["features", "scheme"], sort=False).mean().round(3)
    (ROOT / "reports" / "results").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "reports" / "results" / "leakage_check.csv")
    print(out.to_string())


if __name__ == "__main__":
    main()
