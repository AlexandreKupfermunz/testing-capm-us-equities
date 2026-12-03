"""
10 portfolios sorted on past beta (Black-Jensen-Scholes).

Each January of year Y (2005 to 2024):
    1. pre-ranking beta of each stock on the 60 months of years Y-5 to Y-1
       (at least MIN_MONTHS months, and still listed in December Y-1)
    2. sort stocks on this beta, split into N_PORTFOLIOS groups
    3. equal-weighted excess return of each group, every month of year Y

No look-ahead: the sort only uses past data.
A stock that disappears during the year leaves its portfolio after its last return.

Outputs:
    data/processed/portfolio_returns.parquet
    results/tables/portfolio_returns.csv
    results/tables/portfolio_formation.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

N_PORTFOLIOS = 10
WINDOW_YEARS = 5
MIN_MONTHS = 36
FIRST_YEAR = 2005
LAST_YEAR = 2024


def ols_beta(data):
    x = data["mktrf"].to_numpy(dtype="float64")
    y = data["ret_excess"].to_numpy(dtype="float64")
    covariance = np.cov(x, y, ddof=1)
    return covariance[0, 1] / covariance[0, 0]


def pre_ranking_betas(sample, year):
    start = (year - WINDOW_YEARS) * 100 + 1
    end = (year - 1) * 100 + 12
    window = sample[(sample["yyyymm"] >= start) & (sample["yyyymm"] <= end)]

    rows = []
    for permno, firm_data in window.groupby("permno"):
        if len(firm_data) < MIN_MONTHS:
            continue
        if firm_data["yyyymm"].max() < end:
            continue
        rows.append({"permno": permno, "pre_beta": ols_beta(firm_data)})
    return pd.DataFrame(rows)


def assign_portfolios(betas):
    """Portfolio 1 = lowest beta, portfolio N = highest beta."""
    betas = betas.sort_values("pre_beta").reset_index(drop=True)
    groups = np.array_split(np.arange(len(betas)), N_PORTFOLIOS)
    betas["portfolio"] = 0
    for number, positions in enumerate(groups, start=1):
        betas.loc[positions, "portfolio"] = number
    return betas


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    sample = sample.dropna(subset=["ret_excess", "mktrf"])

    all_returns = []
    all_formations = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        formation = assign_portfolios(pre_ranking_betas(sample, year))
        formation["year"] = year
        all_formations.append(formation)

        in_year = sample[(sample["yyyymm"] // 100) == year]
        merged = in_year.merge(formation[["permno", "portfolio", "pre_beta"]], on="permno")
        monthly = merged.groupby(["yyyymm", "portfolio"], as_index=False).agg(
            ret_excess=("ret_excess", "mean"),
            mktrf=("mktrf", "first"),
            n_stocks=("permno", "count"),
            pre_beta=("pre_beta", "mean"),
        )
        all_returns.append(monthly)

    returns = pd.concat(all_returns, ignore_index=True)
    formations = pd.concat(all_formations, ignore_index=True)

    returns.to_parquet(PROCESSED_DIR / "portfolio_returns.parquet", index=False)
    returns.to_csv(TABLES_DIR / "portfolio_returns.csv", index=False)
    formations.to_csv(TABLES_DIR / "portfolio_formation.csv", index=False)

    print("Months:", returns["yyyymm"].nunique())
    print("Stocks per formation year:")
    print(formations.groupby("year").size().to_string())


if __name__ == "__main__":
    main()
