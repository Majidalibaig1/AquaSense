"""Feature sets, data splits and preprocessing pipelines.

Everything that learns from data (imputation, scaling, selection) sits inside a
scikit-learn Pipeline, so it is fitted on training folds only.
"""
from functools import partial

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import CORE_FEATURES, LAST_DEVELOPMENT_YEAR
from src.data_preprocessing import load_analysis

SEED = 42
TARGET, GROUP = "exceeds_410", "station_id"
SEASON = ["season_sin", "season_cos"]
CHEMISTRY = ["tss_mgl", "nitrate_mgl", "chloride_mgl", "sulfate_mgl"]

# Input columns of each feature set. Location and anything derived from E. coli are excluded.
FEATURE_SETS = {
    "core": [*CORE_FEATURES, *SEASON],
    "turbidity": [*CORE_FEATURES, *SEASON, "turbidity_ntu"],
    "chemistry": [*CORE_FEATURES, *SEASON, "turbidity_ntu", *CHEMISTRY],  # exploratory
}
# Readings that must be present for a row to belong to a set. They are never imputed.
REQUIRED = {"core": [], "turbidity": ["turbidity_ntu"], "chemistry": ["turbidity_ntu", *CHEMISTRY]}
SKEWED = ["conductance_uscm", "turbidity_ntu", *CHEMISTRY]


def oxygen_saturation_mgl(temperature_c):
    """Oxygen (mg/L) that fresh water holds at sea-level pressure (Benson and Krause equation)."""
    k = temperature_c + 273.15
    return np.exp(-139.34411 + 1.575701e5 / k - 6.642308e7 / k**2
                  + 1.243800e10 / k**3 - 8.621949e11 / k**4)


def add_oxygen_percent(X):
    """Add oxygen as a percentage of saturation. Uses one row at a time, so it cannot leak."""
    return X.assign(oxygen_percent=100 * X["dissolved_oxygen_mgl"]
                    / oxygen_saturation_mgl(X["temperature_c"]))


def _names_with_oxygen(_, names):
    return np.array([*names, "oxygen_percent"], dtype=object)


def select_rows(table, feature_set):
    """Keep rows with the required readings and at least one core reading."""
    keep = table[CORE_FEATURES].notna().any(axis=1)
    keep &= table[REQUIRED[feature_set]].notna().all(axis=1)
    return table[keep].reset_index(drop=True)


def load_splits(feature_set):
    """Return development and test tables. Only the final evaluation may use the tests."""
    virginia = select_rows(load_analysis("virginia", development_only=False), feature_set)
    is_dev = virginia["date"].dt.year <= LAST_DEVELOPMENT_YEAR
    dev, test = virginia[is_dev].reset_index(drop=True), virginia[~is_dev].reset_index(drop=True)
    return {
        "development": dev,
        "test_2025": test,
        "test_2025_new_stations": test[~test[GROUP].isin(dev[GROUP])].reset_index(drop=True),
        "test_indiana": select_rows(load_analysis("indiana", development_only=False), feature_set),
    }


def xy(table, feature_set):
    """Inputs, target and station groups."""
    return table[FEATURE_SETS[feature_set]], table[TARGET], table[GROUP]


def grouped_cv(n_splits=5, seed=SEED):
    """Folds with similar exceedance rates and no station in more than one fold.

    Not enough alone: a storm raises E. coli at many stations on the same days, so a model can
    recognise the date from other stations. Use station_year_folds to measure performance.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def station_year_folds(y, stations, years, n_groups=3, *, paired=False, seed=SEED):
    """Folds whose test rows come from stations AND a year that are both absent from training.

    By default every year is combined with every station group, so each row is tested once.
    With paired=True year i is combined only with station group i: fewer folds, used for tuning.
    """
    y, stations, years = np.asarray(y), np.asarray(stations), np.asarray(years)
    unique_years = np.unique(years)
    n_groups = len(unique_years) if paired else n_groups
    group = np.empty(len(y), dtype=int)
    for i, (_, rows) in enumerate(grouped_cv(n_groups, seed).split(y, y, stations)):
        group[rows] = i
    folds = []
    for i, year in enumerate(unique_years):
        for g in [i] if paired else range(n_groups):
            test = (years == year) & (group == g)
            train = (years != year) & (group != g)
            folds.append((np.flatnonzero(train), np.flatnonzero(test)))
    return folds


def make_preprocessor(feature_set, *, log=True, oxygen_percent=True, indicators=False):
    """Log-transform skewed readings, fill gaps with the training median, then standardise."""
    columns = [c for c in FEATURE_SETS[feature_set] if c not in SEASON]
    if oxygen_percent:
        columns = [*columns, "oxygen_percent"]
    skewed = [c for c in columns if log and c in SKEWED]
    plain = [c for c in columns if c not in skewed]

    def fill_and_scale():
        return [("impute", SimpleImputer(strategy="median", add_indicator=indicators)),
                ("scale", StandardScaler())]

    log_step = ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
    transform = ColumnTransformer([
        ("plain", Pipeline(fill_and_scale()), plain),
        ("log", Pipeline([log_step, *fill_and_scale()]), skewed),
        ("season", "passthrough", SEASON),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    oxygen = FunctionTransformer(add_oxygen_percent, feature_names_out=_names_with_oxygen)
    steps = [("oxygen", oxygen)] if oxygen_percent else []
    return Pipeline([*steps, ("columns", transform)])


def make_pipeline(model, feature_set, *, k_best=None, **options):
    """Full pipeline: preprocessing, optional feature selection, model."""
    steps = [("prepare", make_preprocessor(feature_set, **options))]
    if k_best is not None:
        score = partial(mutual_info_classif, random_state=SEED)
        steps.append(("select", SelectKBest(score, k=k_best)))
    return Pipeline([*steps, ("model", model)])
