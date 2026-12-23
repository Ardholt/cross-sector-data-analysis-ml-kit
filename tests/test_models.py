import numpy as np
import pandas as pd

from kit import models as m


def _auc_brute(y, s):
    pos = [a for a, t in zip(s, y) if t == 1]
    neg = [a for a, t in zip(s, y) if t == 0]
    total = 0.0
    for p in pos:
        for q in neg:
            total += 1.0 if p > q else 0.5 if p == q else 0.0
    return total / (len(pos) * len(neg))


def test_auc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    s = np.round(rng.random(60), 1)                 # forces ties
    assert abs(m.auc(y, s) - _auc_brute(y, s)) < 1e-12


def test_auc_edge_cases():
    assert m.auc([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2]) == 1.0
    assert m.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(m.auc([1, 1, 1], [0.1, 0.2, 0.3]))


def test_log_loss_and_brier_by_hand():
    y = np.array([1, 0, 1])
    p = np.array([0.8, 0.3, 0.5])
    expected = -np.mean([np.log(0.8), np.log(0.7), np.log(0.5)])
    assert abs(m.log_loss(y, p) - expected) < 1e-12
    assert abs(m.brier(y, p) - np.mean([0.04, 0.09, 0.25])) < 1e-12


def test_ols_recovers_noiseless_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = 2.0 + X @ np.array([1.5, -0.5, 0.0])
    beta = m.fit_ols(X, y)
    assert np.allclose(beta, [2.0, 1.5, -0.5, 0.0], atol=1e-8)


def test_logistic_recovers_signs_and_rough_size():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5000, 2))
    true = np.array([-1.0, 0.8, -0.6])
    p = 1 / (1 + np.exp(-(true[0] + X @ true[1:])))
    y = (rng.random(5000) < p).astype(int)
    beta = m.fit_logistic(X, y)
    assert np.all(np.sign(beta[1:]) == np.sign(true[1:]))
    assert np.allclose(beta, true, atol=0.15)


def test_logistic_intercept_is_base_rate_log_odds():
    y = np.array([1] * 30 + [0] * 70)
    X = np.zeros((100, 1))
    beta = m.fit_logistic(X, y, l2=1e-3)
    assert abs(beta[0] - np.log(0.3 / 0.7)) < 1e-6


def test_bootstrap_interval_is_zero_when_predictions_identical():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    lo, hi = m.bootstrap_difference(y, p, p, m.log_loss, n_boot=200, seed=0)
    assert lo == 0.0 and hi == 0.0


def test_standardise_handles_constant_column():
    X = np.column_stack([np.arange(5.0), np.ones(5)])
    mu, sd = m.standardise(X)
    assert np.all(sd > 0)
