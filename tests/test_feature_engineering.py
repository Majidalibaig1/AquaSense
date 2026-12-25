import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import (FEATURE_SETS, REQUIRED, grouped_cv, make_pipeline,
                                     make_preprocessor, oxygen_saturation_mgl, select_rows,
                                     station_year_folds)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 600
    t = pd.DataFrame({c: rng.lognormal(1, .5, n) for c in FEATURE_SETS["chemistry"]})
    t["season_sin"], t["season_cos"] = np.sin(np.arange(n)), np.cos(np.arange(n))
    t["exceeds_410"] = (t["turbidity_ntu"] + rng.normal(0, 1, n) > 4).astype(int)
    t["station_id"] = [f"S{i % 60}" for i in range(n)]
    t.loc[::10, "ph"] = np.nan
    return t


# Published freshwater values at sea-level pressure, mg/L.
@pytest.mark.parametrize("celsius, expected", [(0, 14.62), (10, 11.29), (20, 9.09), (30, 7.56)])
def test_oxygen_saturation_matches_published_table(celsius, expected):
    assert oxygen_saturation_mgl(celsius) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_no_leaking_or_location_columns(name):
    banned = {"ecoli", "n_ecoli", "ecoli_unit", "any_left", "any_right", "exceeds_410", "station_id",
              "huc8", "latitude", "longitude", "brackish", "date"}
    assert not banned & set(FEATURE_SETS[name])


def test_folds_never_share_a_station(table):
    for train, test in grouped_cv().split(table, table["exceeds_410"], table["station_id"]):
        assert not set(table["station_id"].iloc[train]) & set(table["station_id"].iloc[test])


@pytest.mark.parametrize("paired, folds", [(False, 12), (True, 4)])
def test_station_year_folds_hold_out_both(table, paired, folds):
    years = np.repeat([2021, 2022, 2023, 2024], 150)
    stations = table["station_id"].to_numpy()
    out = station_year_folds(table["exceeds_410"], stations, years, paired=paired)
    assert len(out) == folds
    for train, test in out:
        assert len(train) and len(test)
        assert not set(stations[train]) & set(stations[test])
        assert not set(years[train]) & set(years[test])
    if not paired:
        assert sorted(np.concatenate([t for _, t in out])) == list(range(len(table)))


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_preprocessor_learns_only_from_training_rows(table, name):
    X = table[FEATURE_SETS[name]]
    train, test = X.iloc[:400], X.iloc[400:]
    fitted = make_preprocessor(name).fit(train)
    before = fitted.transform(train)
    # Extreme test rows must not alter how any other row is transformed.
    extreme = test.assign(conductance_uscm=1e6, ph=99.0)
    together = fitted.transform(pd.concat([train, extreme]))
    pd.testing.assert_frame_equal(before, together.iloc[:400])
    # Gaps are filled with the training median, which standardises to a value set by training data.
    learned = fitted.named_steps["columns"].named_transformers_["plain"].named_steps["impute"]
    position = list(learned.feature_names_in_).index("ph")
    assert learned.statistics_[position] == pytest.approx(train["ph"].median())


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_output_is_complete_and_scaled(table, name):
    out = make_preprocessor(name).fit_transform(table[FEATURE_SETS[name]])
    assert out.notna().all().all() and np.isfinite(out.to_numpy()).all()
    scaled = out.drop(columns=["season_sin", "season_cos"])
    assert np.allclose(scaled.mean(), 0, atol=1e-8) and np.allclose(scaled.std(ddof=0), 1)


def test_missing_value_never_seen_in_training_is_handled(table):
    X = table[FEATURE_SETS["core"]].fillna(7)
    test = X.iloc[:5].assign(temperature_c=np.nan)
    assert make_preprocessor("core").fit(X).transform(test).notna().all().all()


def test_select_rows_requires_readings(table):
    table.loc[0, "turbidity_ntu"] = np.nan
    table.loc[1, ["temperature_c", "ph", "dissolved_oxygen_mgl", "conductance_uscm"]] = np.nan
    assert len(select_rows(table, "core")) == 599
    assert len(select_rows(table, "turbidity")) == 598
    assert select_rows(table, "chemistry")[REQUIRED["chemistry"]].notna().all().all()


def test_selection_is_fitted_inside_the_pipeline(table):
    X, y = table[FEATURE_SETS["turbidity"]], table["exceeds_410"]
    model = make_pipeline(LogisticRegression(), "turbidity", k_best=2).fit(X, y)
    chosen = model[:-1].get_feature_names_out()
    assert len(chosen) == 2 and "turbidity_ntu" in chosen
    assert model.predict_proba(X).shape == (600, 2)
