"""
Mean-variance diagram, minimum-variance frontier and diversification (in sample).

Only the firms with all 300 months are used (balanced panel).
This creates a survivorship bias: the picture is too optimistic.

All returns are monthly excess returns. CSV outputs are annualised.

Outputs (results/tables/):
    mv_assets.csv, mv_frontier.csv, mv_portfolios.csv, mv_weights.csv, diversification.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

import optimizers as opt

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

N_RANDOM = 1000
SEED = 42


def annual_point(weights, mean, cov):
    return 12.0 * (weights @ mean), np.sqrt(12.0 * (weights @ cov @ weights))


def unconstrained_frontier(mean, cov, targets):
    ones = np.ones(len(mean))
    inv_ones = np.linalg.solve(cov, ones)
    inv_mean = np.linalg.solve(cov, mean)
    a = ones @ inv_ones
    b = ones @ inv_mean
    c = mean @ inv_mean
    variance = (a * targets ** 2 - 2.0 * b * targets + c) / (a * c - b ** 2)
    return np.sqrt(variance)


def diversification_curve(returns):
    """Average volatility of random equal-weighted portfolios of n stocks."""
    generator = np.random.default_rng(SEED)
    n_assets = returns.shape[1]
    cov = np.cov(returns, rowvar=False)
    rows = []
    for size in range(1, n_assets + 1):
        vols = []
        for _ in range(N_RANDOM):
            chosen = generator.choice(n_assets, size=size, replace=False)
            variance = cov[np.ix_(chosen, chosen)].mean()
            vols.append(np.sqrt(12.0 * variance))
        rows.append({"n_stocks": size, "mean_vol": np.mean(vols)})
    return pd.DataFrame(rows)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    universe = pd.read_parquet(PROCESSED_DIR / "universe_dec1999.parquet")

    wide = sample.pivot(index="yyyymm", columns="permno", values="ret_excess").sort_index()
    wide = wide.dropna(axis=1).astype("float64")
    market = sample.drop_duplicates(subset="yyyymm").set_index("yyyymm")["mktrf"]
    market = market.loc[wide.index].to_numpy(dtype="float64")

    returns = wide.to_numpy()
    mean = returns.mean(axis=0)
    cov = np.cov(returns, rowvar=False)
    n_assets = len(mean)
    tickers = universe.set_index("permno").loc[wide.columns, "ticker"].to_numpy()

    assets = pd.DataFrame({"permno": wide.columns, "ticker": tickers,
                           "mean": 12.0 * mean, "vol": np.sqrt(12.0 * np.diag(cov))})
    assets.to_csv(TABLES_DIR / "mv_assets.csv", index=False)

    portfolios = {
        "1/N": np.ones(n_assets) / n_assets,
        "GMV": opt.gmv_weights(cov),
        "GMV long only": opt.long_only_gmv_weights(cov),
        "Tangency long only": opt.long_only_tangency_weights(mean, cov),
    }
    tangency = opt.tangency_weights(mean, cov)
    if tangency is not None:
        portfolios["Tangency"] = tangency

    points = []
    weights_rows = []
    for name, weights in portfolios.items():
        port_mean, port_vol = annual_point(weights, mean, cov)
        points.append({"portfolio": name, "mean": port_mean, "vol": port_vol,
                       "sharpe": port_mean / port_vol,
                       "gross_leverage": np.abs(weights).sum(),
                       "max_weight": weights.max(), "min_weight": weights.min(),
                       "n_held": int((np.abs(weights) > 0.001).sum())})
        for permno, ticker, weight in zip(wide.columns, tickers, weights):
            weights_rows.append({"portfolio": name, "permno": permno, "ticker": ticker, "weight": weight})

    market_mean = 12.0 * market.mean()
    market_vol = np.sqrt(12.0) * market.std(ddof=1)
    points.append({"portfolio": "Market", "mean": market_mean, "vol": market_vol,
                   "sharpe": market_mean / market_vol})
    points = pd.DataFrame(points)
    points.to_csv(TABLES_DIR / "mv_portfolios.csv", index=False)
    pd.DataFrame(weights_rows).to_csv(TABLES_DIR / "mv_weights.csv", index=False)

    targets = np.linspace(-0.005, 0.025, 200)
    frontier = pd.DataFrame({"type": "Short sales allowed", "mean": 12.0 * targets,
                             "vol": np.sqrt(12.0) * unconstrained_frontier(mean, cov, targets)})
    rows = []
    low = portfolios["GMV long only"] @ mean
    for target in np.linspace(low, mean.max(), 60):
        weights = opt.long_only_target_weights(mean, cov, target)
        port_mean, port_vol = annual_point(weights, mean, cov)
        rows.append({"type": "No short sales", "mean": port_mean, "vol": port_vol})
    frontier = pd.concat([frontier, pd.DataFrame(rows)], ignore_index=True)
    frontier.to_csv(TABLES_DIR / "mv_frontier.csv", index=False)

    curve = diversification_curve(returns)
    curve["market_vol"] = market_vol
    curve.to_csv(TABLES_DIR / "diversification.csv", index=False)

    print("Firms with full history:", n_assets, "months:", len(returns))
    print(points.round(3).to_string(index=False))
    print(curve[curve["n_stocks"].isin([1, 2, 5, 10, 20, 30, n_assets])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
