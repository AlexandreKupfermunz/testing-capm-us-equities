"""
Fama-MacBeth regressions.

Every month t, one cross-sectional regression:
    ret_excess(i,t) = g0(t) + g1(t) * beta(i) [+ g2(t) * beta(i)^2 + g3(t) * resid_var(i)] + u(i,t)

Final estimate = time average of g(t).
t-stat = mean / (std / sqrt(number of months)).
This takes into account the correlation between assets in a given month.

Four versions:
    stocks_fixed_2000    stocks, one beta per stock estimated on 2000-2024
    stocks_fixed_2005    stocks, one beta per stock estimated on 2005-2024
    stocks_rolling_2005  stocks, beta from the previous 60 months (no look-ahead)
    portfolios_2005      10 beta-sorted portfolios, post-formation betas

Run time_series_betas.py, beta_sorted.py and cross_section.py first.

Outputs:
    results/tables/fama_macbeth.csv           (averages and t-stats)
    results/tables/fama_macbeth_monthly.csv   (all monthly gammas)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from cross_section import market_premium, time_series_stats

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

WINDOW_MONTHS = 60
MIN_MONTHS = 36
START_LATE = 200501


def add_months(yyyymm, shift):
    year = yyyymm // 100
    month = yyyymm % 100
    total = year * 12 + (month - 1) + shift
    return (total // 12) * 100 + (total % 12) + 1


def rolling_characteristics(sample, first_month):
    """Beta and residual variance of each stock on the months t-60 to t-1."""
    months = sorted(sample.loc[sample["yyyymm"] >= first_month, "yyyymm"].unique())
    rows = []
    for month in months:
        start = add_months(int(month), -WINDOW_MONTHS)
        window = sample[(sample["yyyymm"] >= start) & (sample["yyyymm"] < month)]
        current = sample[sample["yyyymm"] == month]
        window = window[window["permno"].isin(current["permno"])]
        stats_table = time_series_stats(window, "permno")
        merged = current[["permno", "yyyymm", "ret_excess"]].merge(
            stats_table[["permno", "beta", "beta_sq", "resid_var"]], on="permno")
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def monthly_regressions(panel, regressors):
    rows = []
    for month, data in panel.groupby("yyyymm"):
        y = data["ret_excess"].to_numpy(dtype="float64")
        x = data[regressors].to_numpy(dtype="float64")
        x = np.column_stack([np.ones(len(y)), x])
        coefs = np.linalg.lstsq(x, y, rcond=None)[0]
        row = {"yyyymm": month, "n_assets": len(y), "const": coefs[0]}
        for position, name in enumerate(regressors, start=1):
            row[name] = coefs[position]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(gammas, regressors, label, premium):
    rows = []
    n_months = len(gammas)
    for name in ["const"] + regressors:
        mean = gammas[name].mean()
        se = gammas[name].std(ddof=1) / np.sqrt(n_months)
        if name == "beta":
            capm_value = premium
        else:
            capm_value = 0.0
        rows.append({
            "version": label,
            "term": name,
            "mean": mean,
            "se": se,
            "t_vs_zero": mean / se,
            "capm_value": capm_value,
            "t_vs_capm": (mean - capm_value) / se,
            "n_months": n_months,
            "avg_assets": gammas["n_assets"].mean(),
        })
    return rows


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    sample = sample.dropna(subset=["ret_excess", "mktrf"])
    sample["ret_excess"] = sample["ret_excess"].astype("float64")
    late = sample[sample["yyyymm"] >= START_LATE]

    columns = ["permno", "beta", "beta_sq", "resid_var"]
    fixed_2000 = sample[["permno", "yyyymm", "ret_excess"]].merge(
        time_series_stats(sample, "permno")[columns], on="permno")
    fixed_2005 = late[["permno", "yyyymm", "ret_excess"]].merge(
        time_series_stats(late, "permno")[columns], on="permno")
    rolling = rolling_characteristics(sample, START_LATE)

    returns = pd.read_parquet(PROCESSED_DIR / "portfolio_returns.parquet")
    portfolios = returns[["portfolio", "yyyymm", "ret_excess"]].merge(
        time_series_stats(returns, "portfolio")[["portfolio", "beta", "beta_sq", "resid_var"]],
        on="portfolio")

    versions = [
        ("stocks_fixed_2000", fixed_2000, market_premium(sample)),
        ("stocks_fixed_2005", fixed_2005, market_premium(late)),
        ("stocks_rolling_2005", rolling, market_premium(late)),
        ("portfolios_2005", portfolios, market_premium(late)),
    ]

    summary = []
    monthly = []
    for label, panel, premium in versions:
        for model, regressors in [("beta", ["beta"]), ("full", ["beta", "beta_sq", "resid_var"])]:
            gammas = monthly_regressions(panel, regressors)
            summary = summary + summarize(gammas, regressors, label + "_" + model, premium)
            gammas["version"] = label + "_" + model
            monthly.append(gammas)

    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES_DIR / "fama_macbeth.csv", index=False)
    pd.concat(monthly, ignore_index=True).to_csv(TABLES_DIR / "fama_macbeth_monthly.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
