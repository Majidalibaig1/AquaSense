"""Small summary files for the dashboard, so that it runs without the full data.

Usage:  python -m src.dashboard_data
Writes models/final_reference.json and reports/results/dashboard_*.csv.
"""
import json

import joblib
import numpy as np
import pandas as pd

from src.config import ORGANIZATIONS
from src.data_preprocessing import load_analysis
from src.feature_engineering import FEATURE_SETS, load_splits
from src.final_model import alert_metrics
from src.predict import MODEL, READINGS, REFERENCE
from src.train import RESULTS, RUNS

BINS = 10


def reference(dev):
    """Average prepared inputs (for explanations) and the usual range of each reading."""
    model = joblib.load(MODEL)
    means = model[:-1].transform(dev[FEATURE_SETS["turbidity"]]).mean()
    return {"means": means.to_dict(),
            "usual_range": {c: dev[c].quantile([.01, .99]).round(4).tolist() for c in READINGS}}


def exceedance_by_level(t):
    """Exceedance in ten equal-sized groups of each reading, split by year."""
    rows = []
    for c in READINGS:
        d = t.dropna(subset=[c])
        group = pd.qcut(d[c], BINS, labels=False, duplicates="drop")
        middle = d.groupby(group)[c].median()
        g = d.groupby([group.rename("group"), d["date"].dt.year.rename("year")])["exceeds_410"]
        rows.append(g.agg(samples="size", exceed="sum").reset_index()
                    .assign(reading=c, middle=lambda r: r["group"].map(middle)))
    return pd.concat(rows, ignore_index=True)


def by_month(t):
    keys = [t["date"].dt.year.rename("year"), t["date"].dt.month.rename("month")]
    return t.groupby(keys)["exceeds_410"].agg(samples="size", exceed="sum").reset_index()


def by_station(t):
    return t.groupby("station_id").agg(latitude=("latitude", "first"), longitude=("longitude", "first"),
                                       samples=("exceeds_410", "size"),
                                       exceed=("exceeds_410", "sum")).reset_index()


def thresholds(t):
    y, s = t["exceeds_410"].to_numpy(), t["score"].to_numpy()
    keep = ["recall", "precision", "alert_share", "tp", "fp", "fn", "tn"]
    return pd.DataFrame([{"threshold": x, **{k: alert_metrics(y, s, x)[k] for k in keep}}
                         for x in np.arange(.02, .81, .01).round(2)])


def similar_predictions(t):
    """What happened to held-out samples given a similar prediction."""
    g = t.groupby(pd.qcut(t["score"], BINS))
    out = g["exceeds_410"].agg(samples="size", exceed="sum")
    out.insert(0, "low", [i.left for i in out.index])
    out.insert(1, "high", [i.right for i in out.index])
    out.iloc[0, 0], out.iloc[-1, 1] = 0, 1
    return out.reset_index(drop=True)


def examples():
    """The three Virginia 2025 samples explained in Phase 7."""
    from src.error_analysis import load
    from src.explain import pick_examples
    t = load()[0]["Virginia 2025"].reset_index(drop=True)
    chosen = pick_examples(t)
    return t.loc[list(chosen.values()), ["date", "ecoli", *READINGS]].assign(example=list(chosen))


def main():
    REFERENCE.write_text(json.dumps(reference(load_splits("turbidity")["development"]), indent=2))
    states = {s: load_analysis(s) for s in ORGANIZATIONS}  # 2021 to 2024
    for name, make in {"levels": exceedance_by_level, "months": by_month, "stations": by_station}.items():
        table = pd.concat([make(t).assign(state=s.title()) for s, t in states.items()])
        table.round(5).to_csv(RESULTS / f"dashboard_{name}.csv", index=False)
    examples().to_csv(RESULTS / "dashboard_examples.csv", index=False)
    held_out = pd.read_parquet(RUNS / "final_held_out_final.parquet")
    thresholds(held_out).round(4).to_csv(RESULTS / "dashboard_thresholds.csv", index=False)
    similar_predictions(held_out).round(4).to_csv(RESULTS / "dashboard_similar.csv", index=False)


if __name__ == "__main__":
    main()
