"""
Is the Sharpe ratio of each strategy different from the market's? (out of sample)

Circular block bootstrap of the months (the same months are drawn for all
strategies, so the pairing with the market is kept). For each draw we compute
    diff = Sharpe(strategy) - Sharpe(market)
and report the observed difference, a 95% percentile interval and a two-sided
bootstrap p-value. Blocks keep part of the autocorrelation and the volatility
clustering. Sharpe = annualised mean / annualised volatility of monthly excess returns.

Input:  results/tables/oos_returns.csv   (run backtest.py first)
Output: results/tables/oos_sharpe_bootstrap.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "results" / "tables"

N_DRAWS = 10000
BLOCK_LENGTH = 6
SEED = 42


def sharpe(returns):
    """Annualised Sharpe ratio, one value per column."""
    mean = 12.0 * returns.mean(axis=0)
    vol = np.sqrt(12.0) * returns.std(axis=0, ddof=1)
    return mean / vol


def block_indices(n_obs, block_length, generator):
    """Circular block bootstrap: indices of one resampled series of length n_obs."""
    n_blocks = int(np.ceil(n_obs / block_length))
    starts = generator.integers(0, n_obs, size=n_blocks)
    indices = []
    for start in starts:
        for step in range(block_length):
            indices.append((start + step) % n_obs)
    return np.array(indices[:n_obs])


def main():
    returns = pd.read_csv(TABLES_DIR / "oos_returns.csv").set_index("yyyymm")
    strategies = [c for c in returns.columns if c != "Market"]
    data = returns[strategies + ["Market"]].to_numpy(dtype="float64")
    n_obs = data.shape[0]

    observed = sharpe(data)
    observed_diff = observed[:-1] - observed[-1]

    generator = np.random.default_rng(SEED)
    diffs = np.empty((N_DRAWS, len(strategies)))
    for draw in range(N_DRAWS):
        idx = block_indices(n_obs, BLOCK_LENGTH, generator)
        sample_sharpe = sharpe(data[idx])
        diffs[draw] = sample_sharpe[:-1] - sample_sharpe[-1]

    rows = []
    for j, name in enumerate(strategies):
        centered = diffs[:, j] - diffs[:, j].mean()
        p_value = float(np.mean(np.abs(centered) >= abs(observed_diff[j])))
        rows.append({
            "strategy": name,
            "sharpe": observed[j],
            "sharpe_market": observed[-1],
            "diff": observed_diff[j],
            "ci_low": np.percentile(diffs[:, j], 2.5),
            "ci_high": np.percentile(diffs[:, j], 97.5),
            "p_value": p_value,
            "n_months": n_obs,
            "block_length": BLOCK_LENGTH,
            "n_draws": N_DRAWS,
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "oos_sharpe_bootstrap.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
