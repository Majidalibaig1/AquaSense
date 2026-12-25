import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.predict import CONTRIBUTION, LIMITS, READINGS, Predictor, check_readings

GOOD = {"temperature_c": 22, "ph": 7.4, "dissolved_oxygen_mgl": 7.5, "conductance_uscm": 180,
        "turbidity_ntu": 12}


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


def test_contributions_add_up_to_the_probability(predictor):
    r = predictor.predict(GOOD, "2025-07-15")
    assert 1 / (1 + np.exp(-(r.base + r.contributions.sum()))) == pytest.approx(r.probability)
    assert r.alert == (r.probability >= 0.1207)


def test_more_turbidity_raises_the_prediction(predictor):
    p = [predictor.predict({**GOOD, "turbidity_ntu": v}, "2025-07-15").probability for v in (2, 12, 80)]
    assert p == sorted(p) and p[0] < p[2]


def test_missing_reading_is_reported_and_filled(predictor):
    r = predictor.predict({**GOOD, "ph": None}, "2025-07-15")
    assert 0 < r.probability < 1 and any("pH" in w for w in r.warnings)


def test_clear_and_unusual_water_give_warnings(predictor):
    assert any("blind spot" in w for w in predictor.predict({**GOOD, "turbidity_ntu": 2}, "2025-07-15").warnings)
    assert any("unusual" in w for w in predictor.predict({**GOOD, "ph": 3}, "2025-07-15").warnings)
    assert predictor.predict(GOOD, "2025-07-15").warnings == []


@pytest.mark.parametrize("bad", [{"turbidity_ntu": None}, {"ph": 15}, {"turbidity_ntu": -1}, {"ecoli": 5},
                                 {"temperature_c": float("inf")},
                                 {c: None for c in READINGS if c != "turbidity_ntu"}])
def test_impossible_input_is_refused(bad):
    with pytest.raises(ValueError):
        check_readings({**GOOD, **bad})


def test_groups_and_limits_match_the_model(predictor):
    assert set(predictor.means.index) == set(CONTRIBUTION)
    assert set(LIMITS) == set(READINGS)


@pytest.mark.skipif(not (PROCESSED_DIR / "virginia_station_days.parquet").exists(), reason="needs data")
def test_agrees_with_the_pipeline_and_shap_on_real_rows(predictor):
    from src.explain import Explainer
    from src.feature_engineering import load_splits
    splits = load_splits("turbidity")
    t = splits["test_2025"].dropna(subset=READINGS).head(25)
    e = Explainer(background=splits["development"])
    expected = e.columns(t)
    for i, row in t.iterrows():
        r = predictor.predict(row[READINGS].to_dict(), row["date"])
        X = pd.DataFrame([row[e.model.feature_names_in_].astype(float)])
        assert r.probability == pytest.approx(e.model.predict_proba(X)[0, 1])
        shap = expected.loc[i].groupby(expected.columns.map(CONTRIBUTION)).sum()
        pd.testing.assert_series_equal(r.contributions, shap, check_names=False)
