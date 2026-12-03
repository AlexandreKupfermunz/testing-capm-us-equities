"""
Cross-sectional tests of the CAPM.

    Model 1: mean_ret(i) = g0 + g1 * beta(i) + u(i)
    Model 2: mean_ret(i) = g0 + g1 * beta(i) + g2 * beta(i)^2 + g3 * resid_var(i) + u(i)

CAPM predicts: g0 = 0, g1 = average market excess return, g2 = 0, g3 = 0.

Three sets of test assets:
    - stocks, 2000-2024 (naive)
    - stocks, 2005-2024 (same period as the portfolios)
    - 10 portfolios sorted on past beta, 2005-2024
      (run src/portfolio/beta_sorted.py first)

Also: joint F test (GRS) that all portfolio alphas are zero.

Limits: OLS standard errors ignore the correlation between assets.

Outputs:
    results/tables/cross_section_naive.csv
    results/tables/cross_section_portfolios.csv
    results/tables/portfolio_betas.csv
    results/tables/grs_test.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

MIN_MONTHS = 36
START_PORTFOLIOS = 200501


def market_premium(sample):
    """Average monthly market excess return, each month counted once."""
    months = sample[["yyyymm", "mktrf"]].dropna().drop_duplicates(subset="yyyymm")
    return float(months["mktrf"].astype("float64").mean())


def run_regression(data, regressors, model_name, premium):
    y = data["mean_excess_ret"].astype("float64")
    x = sm.add_constant(data[regressors].astype("float64"))
    result = sm.OLS(y, x).fit()

    rows = []
    for name in result.params.index:
        if name == "beta":
            capm_value = premium
        else:
            capm_value = 0.0

        coef = result.params[name]
        se = result.bse[name]
        rows.append({
            "model": model_name,
            "term": name,
            "coef": coef,
            "se": se,
            "t_vs_zero": coef / se,
            "capm_value": capm_value,
            "t_vs_capm": (coef - capm_value) / se,
            "r2": result.rsquared,
            "n_assets": int(result.nobs),
        })
    return rows


def time_series_stats(data, id_column):
    """Full-window beta, alpha, residual variance and mean return of each asset."""
    rows = []
    for asset, asset_data in data.groupby(id_column):
        if len(asset_data) < MIN_MONTHS:
            continue
        y = asset_data["ret_excess"].to_numpy(dtype="float64")
        x = sm.add_constant(asset_data["mktrf"].to_numpy(dtype="float64"))
        result = sm.OLS(y, x).fit()
        rows.append({
            id_column: asset,
            "n_months": len(y),
            "alpha": result.params[0],
            "t_alpha": result.tvalues[0],
            "beta": result.params[1],
            "se_beta": result.bse[1],
            "resid_var": result.scale,
            "r2": result.rsquared,
            "mean_excess_ret": float(np.mean(y)),
        })
    table = pd.DataFrame(rows)
    table["beta_sq"] = table["beta"] ** 2
    return table


def grs_test(returns):
    """Gibbons-Ross-Shanken joint F test with one factor (balanced panel)."""
    wide = returns.pivot(index="yyyymm", columns="portfolio", values="ret_excess")
    market = returns.drop_duplicates(subset="yyyymm").set_index("yyyymm")["mktrf"]
    market = market.loc[wide.index].to_numpy(dtype="float64")

    y = wide.to_numpy(dtype="float64")
    t_obs, n_assets = y.shape
    x = sm.add_constant(market)
    coefs = np.linalg.lstsq(x, y, rcond=None)[0]
    alphas = coefs[0]
    residuals = y - x @ coefs
    sigma = residuals.T @ residuals / t_obs

    sharpe_sq = market.mean() ** 2 / market.var()
    quad = alphas @ np.linalg.solve(sigma, alphas)
    f_stat = (t_obs - n_assets - 1) / n_assets * quad / (1.0 + sharpe_sq)
    p_value = stats.f.sf(f_stat, n_assets, t_obs - n_assets - 1)
    return {"f_stat": f_stat, "df1": n_assets, "df2": t_obs - n_assets - 1,
            "p_value": p_value, "mean_abs_alpha": np.abs(alphas).mean()}


def both_models(assets, label, premium):
    rows = run_regression(assets, ["beta"], label + "_beta", premium)
    rows = rows + run_regression(assets, ["beta", "beta_sq", "resid_var"], label + "_full", premium)
    return rows


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    sample = sample.dropna(subset=["ret_excess", "mktrf"])
    late_sample = sample[sample["yyyymm"] >= START_PORTFOLIOS]

    # (a) naive, full period
    betas = pd.read_parquet(PROCESSED_DIR / "betas_full_period.parquet")
    betas["beta_sq"] = betas["beta"] ** 2
    betas["resid_var"] = betas["resid_vol"] ** 2
    premium_full = market_premium(sample)
    naive = pd.DataFrame(both_models(betas, "naive", premium_full))
    naive.to_csv(TABLES_DIR / "cross_section_naive.csv", index=False)

    # (a bis) stocks and (b) portfolios, 2005-2024
    premium_late = market_premium(late_sample)
    stocks_late = time_series_stats(late_sample, "permno")
    returns = pd.read_parquet(PROCESSED_DIR / "portfolio_returns.parquet")
    portfolios = time_series_stats(returns, "portfolio")
    pre = returns.groupby("portfolio", as_index=False)["pre_beta"].mean()
    portfolios = portfolios.merge(pre, on="portfolio")
    portfolios.to_csv(TABLES_DIR / "portfolio_betas.csv", index=False)

    rows = both_models(stocks_late, "stocks_2005", premium_late)
    rows = rows + both_models(portfolios, "portfolios_2005", premium_late)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "cross_section_portfolios.csv", index=False)

    grs = grs_test(returns)
    pd.DataFrame([grs]).to_csv(TABLES_DIR / "grs_test.csv", index=False)

    print("Market premium 2000-2024:", round(premium_full, 5))
    print(naive.round(4).to_string(index=False))
    print("Market premium 2005-2024:", round(premium_late, 5))
    print(table.round(4).to_string(index=False))
    print(portfolios.round(4).to_string(index=False))
    print("GRS:", {k: round(float(v), 4) for k, v in grs.items()})


if __name__ == "__main__":
    main()
