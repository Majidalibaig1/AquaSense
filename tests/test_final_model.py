import numpy as np
import pytest
from sklearn.metrics import accuracy_score, fbeta_score, precision_score, recall_score

from src.final_model import alert_metrics, threshold_for_recall


def test_threshold_is_the_highest_that_reaches_the_recall():
    y = np.array([1] * 10 + [0] * 10)
    score = np.concatenate([np.arange(10) / 10, np.linspace(0, .5, 10)])
    t = threshold_for_recall(y, score, 0.8)
    assert alert_metrics(y, score, t)["recall"] == pytest.approx(0.8)
    assert alert_metrics(y, score, t + 1e-9)["recall"] < 0.8


def test_alert_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 200), rng.random(200)
    m, p = alert_metrics(y, score, 0.6), (score >= 0.6).astype(int)
    assert m["recall"] == pytest.approx(recall_score(y, p))
    assert m["precision"] == pytest.approx(precision_score(y, p))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert m["f2"] == pytest.approx(fbeta_score(y, p, beta=2))
