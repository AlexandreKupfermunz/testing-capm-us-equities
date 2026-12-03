"""
Out-of-sample comparison of portfolio rules.

Each January of year Y (2010 to 2024):
    - keep the firms with all returns in the 120 months before Y (no look-ahead)
    - estimate mean and covariance on these 120 months
    - compute the weights, keep the same target weights every month of year Y
    - a stock that disappears earns an excess return of 0 afterwards (cash)

Covariance: sample, or Ledoit-Wolf (shrinkage to a scaled identity, scikit-learn).
No transaction costs.

Outputs (results/tables/):
    oos_returns.csv, oos_summary.csv, oos_weights.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import optimizers as opt

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

WINDOW_YEARS = 10
FIRST_YEAR = 2010
LAST_YEAR = 2024


def build_weights(window):
    mean = window.mean(axis=0)
    cov_sample = np.cov(window, rowvar=False)
    cov_lw = LedoitWolf().fit(window).covariance_
    n_assets = len(mean)

    weights = {
        "1/N": np.ones(n_assets) / n_assets,
        "GMV sample": opt.gmv_weights(cov_sample),
        "GMV Ledoit-Wolf": opt.gmv_weights(cov_lw),
        "GMV long only": opt.long_only_gmv_weights(cov_sample),
        "Tangency sample": opt.tangency_weights(mean, cov_sample),
        "Tangency Ledoit-Wolf": opt.tangency_weights(mean, cov_lw),
        "Tangency long only": opt.long_only_tangency_weights(mean, cov_sample),
    }
    return weights


def summarize(returns, market):
    rows = []
    for name in returns.columns:
        series = returns[name]
        mean = 12.0 * series.mean()
        vol = np.sqrt(12.0) * series.std(ddof=1)
        beta = np.cov(market, series)[0, 1] / np.var(market, ddof=1)
        wealth = (1.0 + series).cumprod()
        drawdown = (wealth / np.maximum(wealth.cummax(), 1.0) - 1.0).min()
        rows.append({"strategy": name, "mean": mean, "vol": vol, "sharpe": mean / vol,
                     "beta": beta, "alpha": mean - 12.0 * beta * market.mean(),
                     "max_drawdown_excess": drawdown, "n_months": len(series)})
    return pd.DataFrame(rows)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    wide = sample.pivot(index="yyyymm", columns="permno", values="ret_excess").sort_index()
    wide = wide.astype("float64")
    market = sample.drop_duplicates(subset="yyyymm").set_index("yyyymm")["mktrf"]
    market = market.sort_index().astype("float64")

    monthly = []
    weight_rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        start = (year - WINDOW_YEARS) * 100 + 1
        end = (year - 1) * 100 + 12
        window = wide.loc[start:end].dropna(axis=1)
        holding = wide.loc[year * 100 + 1: year * 100 + 12, window.columns].fillna(0.0)

        year_returns = {}
        for name, weights in build_weights(window.to_numpy()).items():
            if weights is None:
                print("No tangency portfolio:", name, year, "-> GMV used instead")
                weights = opt.gmv_weights(np.cov(window.to_numpy(), rowvar=False))
            year_returns[name] = holding.to_numpy() @ weights
            weight_rows.append({"year": year, "strategy": name, "n_assets": len(weights),
                                "gross_leverage": np.abs(weights).sum(),
                                "max_weight": weights.max(), "min_weight": weights.min()})
        table = pd.DataFrame(year_returns, index=holding.index)
        table["Market"] = market.loc[table.index]
        monthly.append(table)

    returns = pd.concat(monthly)
    summary = summarize(returns, market.loc[returns.index])
    weights = pd.DataFrame(weight_rows)
    averages = weights.groupby("strategy", as_index=False)[["gross_leverage", "max_weight"]].mean()
    summary = summary.merge(averages, on="strategy", how="left")

    returns.to_csv(TABLES_DIR / "oos_returns.csv")
    summary.to_csv(TABLES_DIR / "oos_summary.csv", index=False)
    weights.to_csv(TABLES_DIR / "oos_weights.csv", index=False)

    print("Assets per year:", weights.groupby("year")["n_assets"].first().to_dict())
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
