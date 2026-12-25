import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import train
from src.feature_engineering import FEATURE_SETS


@pytest.fixture
def dev():
    rng = np.random.default_rng(1)
    n = 720
    t = pd.DataFrame({c: rng.lognormal(1, .5, n) for c in FEATURE_SETS["turbidity"]})
    t["exceeds_410"] = (t["turbidity_ntu"] + rng.normal(0, .5, n) > 4).astype(int)
    t["station_id"] = [f"S{i % 45}" for i in range(n)]
    t["date"] = pd.to_datetime([f"{2021 + i // 180}-06-01" for i in range(n)])
    return t


@pytest.fixture(autouse=True)
def small(monkeypatch, tmp_path, dev):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "SETS", ["turbidity"])
    # Only development data exists here, so any use of a test split would raise KeyError.
    monkeypatch.setattr(train, "load_splits", lambda s: {"development": dev})
    monkeypatch.setattr(train, "SEARCH", {k: (2, v[1]) for k, v in train.SEARCH.items()})
    monkeypatch.setitem(train.FINAL_SETTINGS, "Random forest", {"model__n_estimators": 10})


@pytest.mark.parametrize("name, variant", [("Turbidity only", "baseline"), ("SVM", "default"),
                                           ("Logistic regression", "tuned"), ("KNN", "tuned")])
def test_every_row_is_scored_once_by_a_model_that_never_saw_its_station_or_year(dev, name, variant,
                                                                        monkeypatch):
    seen = []
    original = train.make_pipeline(None, "turbidity").__class__.fit

    def record(self, X, y=None, **kw):
        if len(X) == record.size:
            seen.append((set(dev.loc[X.index, "station_id"]), set(dev.loc[X.index, "date"])))
        return original(self, X, y, **kw)

    rows = []
    for fold in range(train.OUTER):
        fit_rows, _ = train.outer_folds(dev)[fold]
        record.size = len(fit_rows)
        monkeypatch.setattr(train.Pipeline, "fit", record)
        train.run_job("turbidity", name, variant, fold)
        monkeypatch.setattr(train.Pipeline, "fit", original)
        r = train.joblib.load(next(train.RUNS.glob(f"*{variant}__{fold}.joblib")))
        assert seen and not seen[-1][0] & set(dev.loc[r["test"], "station_id"])
        assert not seen[-1][1] & set(dev.loc[r["test"], "date"])
        rows.extend(r["test"])
    assert sorted(rows) == list(range(len(dev)))


def test_search_covers_every_model_and_scores_rank_the_signal(dev):
    assert set(train.SEARCH) == set(train.MODELS)
    X, y, g = train.xy(dev, "turbidity")
    for name in ("Gradient boosting", "SVM"):
        model, params = train.tune(name, "turbidity", X, y, g, dev["date"].dt.year)
        assert params and average_precision_score(y, train.scores(model, X)) > y.mean()
