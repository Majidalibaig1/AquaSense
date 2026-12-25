"""Choose and lock the final model on development data, then test it once.

Usage:  python -m src.final_model lock     # writes reports/results/final_choice.json and models
        python -m src.final_model test     # opens the 2025 and Indiana data, once
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.config import ROOT
from src.evaluate import weighted_pr_auc
from src.feature_engineering import FEATURE_SETS, SEED, load_splits, make_pipeline
from src.train import RESULTS, RUNS, baselines, outer_folds

MODELS_DIR = ROOT / "models"
CHOICE, TEST_RESULTS = RESULTS / "final_choice.json", RESULTS / "final_test_results.csv"
TARGET_RECALL = 0.80  # project choice, fixed in the Phase 1 design


def final_models():
    """final: main model. core: fallback without turbidity. turbidity_only: baseline."""
    forest = RandomForestClassifier(300, max_features=1, min_samples_leaf=21, random_state=SEED)
    return {
        "final": ("turbidity", make_pipeline(LogisticRegression(max_iter=1000), "turbidity")),
        "turbidity_only": ("turbidity", baselines("turbidity")["Turbidity only"]),
        "core": ("core", make_pipeline(forest, "core")),
    }


def threshold_for_recall(y, score, recall=TARGET_RECALL):
    """Highest threshold that still catches at least this share of exceedances."""
    positives = np.sort(score[y == 1])[::-1]
    return float(positives[int(np.ceil(recall * len(positives))) - 1])


def alert_metrics(y, score, threshold, w=None):
    """Counts and rates when an alert is raised at or above the threshold."""
    w = np.ones(len(y)) if w is None else w
    alert = score >= threshold
    tp, fp = w[alert & (y == 1)].sum(), w[alert & (y == 0)].sum()
    fn, tn = w[~alert & (y == 1)].sum(), w[~alert & (y == 0)].sum()
    return {"recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else np.nan,
            "specificity": tn / (tn + fp), "f1": 2 * tp / (2 * tp + fp + fn),
            "f2": 5 * tp / (5 * tp + 4 * fn + fp), "accuracy": (tp + tn) / w.sum(),
            "alert_share": (tp + fp) / w.sum(), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compare_candidates():
    """Precision each candidate reaches at the target recall, on held-out development scores."""
    t = pd.read_parquet(RUNS / "held_out_turbidity.parquet")
    y, rows = t["exceeds_410"].to_numpy(), []
    for c in [c for c in t if c.endswith("|tuned")] + ["Logistic regression|default",
                                                       "Turbidity only|baseline"]:
        s = t[c].to_numpy()
        m = alert_metrics(y, s, threshold_for_recall(y, s))
        rows.append({"model": c.replace("|", ", "), **{k: m[k] for k in ("recall", "precision",
                     "specificity", "alert_share", "fp", "fn")}})
    return pd.DataFrame(rows).set_index("model").sort_values("precision", ascending=False).round(3)


def lock():
    if TEST_RESULTS.exists():
        raise SystemExit("The test has been run; the choice can no longer change.")
    candidates = compare_candidates()
    candidates.to_csv(RESULTS / "precision_at_80_recall.csv")
    print(candidates.to_string())
    choice = {}
    for name, (feature_set, model) in final_models().items():
        dev = load_splits(feature_set)["development"]
        X, y = dev[FEATURE_SETS[feature_set]], dev["exceeds_410"].to_numpy()
        s = np.empty(len(dev))
        for train, test in outer_folds(dev):
            s[test] = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])[:, 1]
        threshold = threshold_for_recall(y, s)
        m = alert_metrics(y, s, threshold)
        choice[name] = {"feature_set": feature_set, "inputs": FEATURE_SETS[feature_set],
                        "model": str(model[-1]), "threshold": round(threshold, 4),
                        "development_rows": len(dev),
                        "held_out_development": {k: round(float(m[k]), 4) for k in m}}
        joblib.dump(model.fit(X, y), MODELS_DIR / f"{name}.joblib")
        dev[["station_id", "date", "ecoli", "exceeds_410"]].assign(score=s).to_parquet(
            RUNS / f"final_held_out_{name}.parquet", index=False)
    CHOICE.write_text(json.dumps(choice, indent=2))
    print(json.dumps(choice, indent=1))


def intervals(t, threshold, repeats=2000):
    """95% intervals that resample whole stations."""
    rng = np.random.default_rng(SEED)
    codes, stations = pd.factorize(t["station_id"])
    n, y, s = len(stations), t["exceeds_410"].to_numpy(), t["score"].to_numpy()
    w = rng.multinomial(n, np.full(n, 1 / n), repeats)[:, codes].astype(float)
    w = w[(w @ y) > 0]
    alerts = s >= threshold
    hits = w @ (alerts & (y == 1))
    values = {"pr_auc": weighted_pr_auc(y, s, w), "recall": hits / (w @ y),
              "precision": hits / (w @ alerts)}
    return {f"{k}_{side}": np.nanpercentile(v, q) for k, v in values.items()
            for side, q in (("low", 2.5), ("high", 97.5))}


def test():
    if TEST_RESULTS.exists():
        raise SystemExit("The test has already been run. It is meant to be run once.")
    choice, rows = json.loads(CHOICE.read_text()), []
    for name, c in choice.items():
        model, inputs = joblib.load(MODELS_DIR / f"{name}.joblib"), c["inputs"]
        splits = load_splits(c["feature_set"])
        scored = {k: splits[k].assign(score=model.predict_proba(splits[k][inputs])[:, 1])
                  for k in ("test_2025", "test_indiana")}
        known = set(splits["development"]["station_id"])
        year, indiana = scored["test_2025"], scored["test_indiana"]
        parts = {
            "Virginia 2025": year,
            "Virginia 2025, new stations": year[~year["station_id"].isin(known)],
            "Indiana": indiana,
            "Indiana, complete rows": indiana[indiana[inputs].notna().all(axis=1)],
            "Indiana, cfu results": indiana[indiana["ecoli_unit"].eq("cfu/100mL")],
            "Indiana, MPN results": indiana[indiana["ecoli_unit"].eq("MPN/100mL")]}
        for part, t in parts.items():
            y, s = t["exceeds_410"].to_numpy(), t["score"].to_numpy()
            rows.append({"model": name, "test": part, "rows": len(t),
                         "stations": t["station_id"].nunique(), "rate": y.mean(),
                         "mean_predicted": s.mean(), "brier": ((s - y) ** 2).mean(),
                         "pr_auc": weighted_pr_auc(y, s, np.ones((1, len(y))))[0],
                         "roc_auc": roc_auc_score(y, s), **alert_metrics(y, s, c["threshold"]),
                         **intervals(t, c["threshold"])})
        for k, t in scored.items():
            t.to_parquet(RUNS / f"final_{k}_{name}.parquet", index=False)
    pd.DataFrame(rows).round(4).to_csv(TEST_RESULTS, index=False)
    print(pd.DataFrame(rows).round(3).T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["lock", "test"])
    {"lock": lock, "test": test}[parser.parse_args().step]()
