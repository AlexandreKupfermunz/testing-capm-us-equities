"""
Portfolio weight functions shared by frontier.py and backtest.py.
All inputs are monthly excess returns.
"""

import numpy as np
from scipy.optimize import minimize


def gmv_weights(cov):
    """Global minimum-variance portfolio, short sales allowed."""
    ones = np.ones(cov.shape[0])
    raw = np.linalg.solve(cov, ones)
    return raw / raw.sum()


def tangency_weights(mean, cov):
    """
    Maximum Sharpe ratio portfolio, short sales allowed.
    Returns None if it does not exist (GMV expected excess return <= 0).
    """
    raw = np.linalg.solve(cov, mean)
    if raw.sum() <= 0:
        return None
    return raw / raw.sum()


def long_only(objective, n_assets, extra_constraints=None):
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if extra_constraints is not None:
        constraints = constraints + extra_constraints
    start = np.ones(n_assets) / n_assets
    result = minimize(objective, start, method="SLSQP", bounds=[(0.0, 1.0)] * n_assets,
                      constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError("Optimisation failed: " + result.message)
    weights = np.clip(result.x, 0.0, None)
    return weights / weights.sum()


def long_only_gmv_weights(cov):
    def variance(w):
        return 1000.0 * (w @ cov @ w)
    return long_only(variance, cov.shape[0])


def long_only_tangency_weights(mean, cov):
    def negative_sharpe(w):
        return -(w @ mean) / np.sqrt(w @ cov @ w)
    return long_only(negative_sharpe, len(mean))


def long_only_target_weights(mean, cov, target):
    """Minimum variance for a given expected return, no short sales."""
    def variance(w):
        return 1000.0 * (w @ cov @ w)
    constraint = {"type": "eq", "fun": lambda w: 100.0 * (w @ mean - target)}
    return long_only(variance, len(mean), [constraint])
