import numpy as np
import pandas as pd
import pytest

from src.experiments import LR
from src.explain import GROUPS, INPUTS, MODEL_COLUMN_GROUP, Explainer, permutation_drops
from src.feature_engineering import make_pipeline


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({c: rng.lognormal(1, .5, 500) for c in INPUTS})
    y = (X["turbidity_ntu"] + rng.normal(0, .5, 500) > 3).astype(int).to_numpy()
    return make_pipeline(LR, "turbidity").fit(X, y), X, y


def test_shap_values_are_exact_and_add_up(fitted):
    model, X, _ = fitted
    e = Explainer(model, X)
    prepared = model[:-1].transform(X)
    exact = (prepared - prepared.mean()) * model[-1].coef_[0]
    assert np.allclose(e.columns(X), exact)
    # Base value plus all contributions must equal the model's own log-odds.
    assert np.allclose(e.base + e.groups(X).sum(axis=1), model.decision_function(X))


def test_every_model_column_belongs_to_a_group(fitted):
    assert set(fitted[0][:-1].get_feature_names_out()) == set(MODEL_COLUMN_GROUP)


def test_permutation_finds_the_real_signal_and_leaves_inputs_unchanged(fitted):
    model, X, y = fitted
    before = X.copy()
    drops = permutation_drops(model, X, y, repeats=3)
    pd.testing.assert_frame_equal(X, before)
    assert max(GROUPS, key=drops.get) == "Turbidity"
    assert abs(drops["pH"]) < 0.02
