import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluate import weighted_pr_auc


@pytest.mark.parametrize("decimals", [6, 1])  # 1 decimal forces many tied scores
def test_fast_pr_auc_matches_scikit_learn(decimals):
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 300), rng.random(300).round(decimals)
    weights = np.vstack([np.ones(300), rng.integers(0, 4, (5, 300))]).astype(float)
    expected = [average_precision_score(y, score, sample_weight=w) for w in weights]
    assert weighted_pr_auc(y, score, weights) == pytest.approx(expected)
