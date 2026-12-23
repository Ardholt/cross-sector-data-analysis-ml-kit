"""Small, dependency-light models and metrics.

Everything here is written out in numpy so the maths can be read in one place:
ordinary least squares for the retail forecast, and logistic regression (Newton's
method, with a small ridge penalty) for the two yes/no outcomes. Metrics and a paired
bootstrap for the difference from the naive baseline live here too.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


# ---------- metrics -------------------------------------------------------

def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    d = np.asarray(y, float) - np.asarray(p, float)
    return float(np.sqrt(np.mean(d * d)))


def log_loss(y, p, eps: float = 1e-15) -> float:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def auc(y, score) -> float:
    """Rank-based ROC AUC (Mann-Whitney), ties counted as half. NaN if one class is absent."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_difference(y, model_p, base_p, metric: Callable, n_boot: int = 1000,
                         seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval for metric(model) - metric(baseline), resampling test rows in pairs."""
    y = np.asarray(y)
    model_p = np.asarray(model_p, float)
    base_p = np.asarray(base_p, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[b] = metric(y[i], model_p[i]) - metric(y[i], base_p[i])
    diffs = diffs[np.isfinite(diffs)]
    return (float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2)))


# ---------- linear regression ---------------------------------------------

def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
    return beta


def predict_ols(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ beta


# ---------- logistic regression -------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, max_iter: int = 50,
                 tol: float = 1e-9) -> np.ndarray:
    """Logistic regression by Newton's method on the mean log-loss with a ridge penalty.

    The intercept is not penalised. Inputs should already be standardised.
    """
    A = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    n, k = A.shape
    beta = np.zeros(k)
    penalty = np.full(k, l2)
    penalty[0] = 0.0
    for _ in range(max_iter):
        p = _sigmoid(A @ beta)
        grad = A.T @ (p - y) / n + penalty * beta
        w = p * (1 - p)
        hess = (A * w[:, None]).T @ A / n + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def predict_logistic(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return _sigmoid(np.column_stack([np.ones(len(X)), np.asarray(X, float)]) @ beta)


def standardise(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd
