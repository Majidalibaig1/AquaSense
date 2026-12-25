"""Phase 6 experiments on development data (Virginia, 2021 to 2024) only.

Usage:  python -m src.experiments
Every variant is scored on the same folds: new stations and a new year.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.config import LAST_DEVELOPMENT_YEAR, PROCESSED_DIR
from src.evaluate import gain_table, weighted_pr_auc
from src.feature_engineering import (FEATURE_SETS, SEED, load_splits, make_pipeline,
                                     select_rows, station_year_folds)
from src.train import RESULTS, RUNS, baselines, outer_folds

LR = LogisticRegression(max_iter=1000)
BALANCED = LogisticRegression(max_iter=1000, class_weight="balanced")
RF = RandomForestClassifier(200, min_samples_leaf=20, max_features=2, random_state=SEED)
REFERENCE = "Logistic regression, all inputs"
OUTLIER_COLUMNS = ["turbidity_ntu", "conductance_uscm", "dissolved_oxygen_mgl", "ph"]


def without_outliers(train):
    """The textbook 1.5 x IQR rule, applied to training rows only."""
    keep = np.ones(len(train), bool)
    for c in OUTLIER_COLUMNS:
        x = np.log1p(train[c]) if c in ("turbidity_ntu", "conductance_uscm") else train[c]
        q1, q3 = x.quantile([.25, .75])
        keep &= ~((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).to_numpy()
    return train[keep]


def brackish_rows():
    t = pd.read_parquet(PROCESSED_DIR / "virginia_station_days.parquet")
    t = t[t["brackish"] & (t["date"].dt.year <= LAST_DEVELOPMENT_YEAR)]
    return select_rows(t, "turbidity")


def held_out_scores(model, columns, dev, folds, target="exceeds_410", edit_train=None):
    out = np.full(len(dev), np.nan)
    for train, test in folds:
        rows = dev.iloc[train]
        if edit_train is not None:
            rows = edit_train(rows, dev.iloc[test])
        out[test] = model.fit(rows[columns], rows[target]).predict_proba(dev.iloc[test][columns])[:, 1]
    return out


def turbidity_variants():
    """name -> (pipeline, input columns, optional change to the training rows)"""
    full, core = FEATURE_SETS["turbidity"], FEATURE_SETS["core"]
    extra = brackish_rows()

    def add_brackish(train, test):
        new = ~extra["date"].dt.year.isin(test["date"].dt.year)
        return pd.concat([train, extra[new]])

    out = {
        REFERENCE: (make_pipeline(LR, "turbidity"), full, None),
        "E3 LR without turbidity": (make_pipeline(LR, "core"), core, None),
        "E3 LR turbidity only": (baselines("turbidity")["Turbidity only"], full, None),
        "E3 RF all inputs": (make_pipeline(RF, "turbidity"), full, None),
        "E3 RF without turbidity": (make_pipeline(RF, "core"), core, None),
        "E5 class weighting": (make_pipeline(BALANCED, "turbidity"), full, None),
        "E6 no log transform": (make_pipeline(LR, "turbidity", log=False), full, None),
        "E6 no oxygen saturation": (make_pipeline(LR, "turbidity", oxygen_percent=False), full, None),
        "E6 outliers deleted": (make_pipeline(LR, "turbidity"), full,
                                lambda train, test: without_outliers(train)),
        "E6 brackish stations added": (make_pipeline(LR, "turbidity"), full, add_brackish),
        "E6 missing-value flags": (make_pipeline(LR, "turbidity", indicators=True), full, None),
    }
    for k in (1, 2, 4, 6):
        out[f"E4 best {k} inputs"] = (make_pipeline(LR, "turbidity", k_best=k), full, None)
    return out


def chemistry_variants():
    full = FEATURE_SETS["chemistry"]
    return {
        "Chemistry rows: core + turbidity": (make_pipeline(LR, "turbidity"),
                                             FEATURE_SETS["turbidity"], None),
        "Chemistry rows: all chemistry": (make_pipeline(LR, "chemistry"), full, None),
        "Chemistry rows: without turbidity": (make_pipeline(LR, "core"), FEATURE_SETS["core"], None),
    }


def run(variants, dev, folds):
    names = list(variants)
    with joblib.parallel_config("loky", inner_max_num_threads=1):
        scores = joblib.Parallel(2)(joblib.delayed(held_out_scores)(m, c, dev, folds, edit_train=e)
                                    for m, c, e in variants.values())
    t = dev[["station_id", "date", "huc8", "ecoli", "exceeds_410"]].copy()
    for i, (_, test) in enumerate(folds):
        t.loc[test, "fold"] = i
    return t.assign(**dict(zip(names, scores)))


def fold_mean_pr_auc(y, score, folds):
    return np.mean([weighted_pr_auc(y[t], score[t], np.ones((1, len(t))))[0] for _, t in folds])


def summary(t, names, reference):
    gains = gain_table(t, reference, [n for n in names if n != reference])
    y = t["exceeds_410"].to_numpy()
    rows = {n: {"pr_auc": np.mean([weighted_pr_auc(d["exceeds_410"].to_numpy(), d[n].to_numpy(),
                                                   np.ones((1, len(d))))[0]
                                   for _, d in t.groupby("fold")]),
                "brier": brier_score_loss(y, t[n]), "mean_predicted": t[n].mean()} for n in names}
    return pd.DataFrame(rows).T.join(gains).round(3)


def label_and_basin_checks(dev):
    """E8: the stricter 320 limit. E2: whole river basins held out instead of stations."""
    full, folds = FEATURE_SETS["turbidity"], outer_folds(dev)
    model, rows = make_pipeline(LR, "turbidity"), []
    strict = dev.assign(exceeds_320=(dev["ecoli"] > 320).astype(int))
    for target in ("exceeds_410", "exceeds_320"):
        y = strict[target].to_numpy()
        s = held_out_scores(model, full, strict, folds, target=target)
        rows.append({"check": f"Label {target}", "rate": y.mean(), "pr_auc": fold_mean_pr_auc(y, s, folds)})
    basins = station_year_folds(dev["exceeds_410"], dev["huc8"], dev["date"].dt.year)
    y = dev["exceeds_410"].to_numpy()
    for name, columns, m in (("all inputs", full, model),
                             ("turbidity only", full, baselines("turbidity")["Turbidity only"])):
        s = held_out_scores(m, columns, dev, basins)
        rows.append({"check": f"New river basins and year, {name}", "rate": y.mean(),
                     "pr_auc": fold_mean_pr_auc(y, s, basins)})
    return pd.DataFrame(rows).set_index("check").round(3)


def main():
    dev = load_splits("turbidity")["development"]
    variants = turbidity_variants()
    t = run(variants, dev, outer_folds(dev))
    t.to_parquet(RUNS / "experiments_turbidity.parquet", index=False)
    a = summary(t, list(variants), REFERENCE)
    a.to_csv(RESULTS / "experiments_turbidity.csv", index_label="variant")
    print(a.to_string(), "\n")

    dev_c = load_splits("chemistry")["development"]
    variants = chemistry_variants()
    b = summary(run(variants, dev_c, outer_folds(dev_c)), list(variants), next(iter(variants)))
    b.to_csv(RESULTS / "experiments_chemistry.csv", index_label="variant")
    print(b.to_string(), "\n")

    c = label_and_basin_checks(dev)
    c.to_csv(RESULTS / "experiments_checks.csv")
    print(c.to_string())
    print("brackish rows with turbidity:", len(brackish_rows()))


if __name__ == "__main__":
    main()
