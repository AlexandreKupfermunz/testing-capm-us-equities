"""
Step 2: time-series betas (naive version, full period).

For each firm i, run OLS on all its available months:
    ret_excess(i,t) = alpha(i) + beta(i) * mktrf(t) + e(i,t)

We report two kinds of standard errors:
    - classic OLS (the naive version asked in the assignment)
    - Newey-West (HAC), robust to autocorrelation and heteroskedasticity

Firms with fewer than MIN_MONTHS months are excluded.

Outputs:
    data/processed/betas_full_period.parquet
    results/tables/betas_full_period.csv   (for plots in R)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

MIN_MONTHS = 36


def newey_west_lags(n_obs):
    """Rule of thumb: floor(4 * (T / 100) ^ (2 / 9))."""
    lags = int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))
    if lags < 1:
        lags = 1
    return lags


def estimate_one_firm(firm_data):
    y = firm_data["ret_excess"].to_numpy(dtype="float64")
    x = sm.add_constant(firm_data["mktrf"].to_numpy(dtype="float64"))
    n_obs = len(y)

    model = sm.OLS(y, x)
    res_ols = model.fit()
    lags = newey_west_lags(n_obs)
    res_nw = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    result = {
        "n_months": n_obs,
        "alpha": res_ols.params[0],
        "beta": res_ols.params[1],
        "se_alpha": res_ols.bse[0],
        "se_beta": res_ols.bse[1],
        "t_alpha": res_ols.tvalues[0],
        "t_beta": res_ols.tvalues[1],
        "se_alpha_nw": res_nw.bse[0],
        "se_beta_nw": res_nw.bse[1],
        "nw_lags": lags,
        "r2": res_ols.rsquared,
        "resid_vol": float(np.std(res_ols.resid, ddof=2)),
        "mean_excess_ret": float(np.mean(y)),
    }
    return result


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    universe = pd.read_parquet(PROCESSED_DIR / "universe_dec1999.parquet")

    sample = sample.dropna(subset=["ret_excess", "mktrf"])

    rows = []
    n_dropped = 0
    for permno, firm_data in sample.groupby("permno"):
        if len(firm_data) < MIN_MONTHS:
            n_dropped = n_dropped + 1
            continue
        result = estimate_one_firm(firm_data)
        result["permno"] = permno
        rows.append(result)

    betas = pd.DataFrame(rows)
    info = universe[["permno", "permco", "ticker", "issuernm", "firm_mktcap", "rank"]]
    betas = betas.merge(info, on="permno", how="left")

    first_columns = ["permno", "permco", "ticker", "issuernm", "rank", "firm_mktcap"]
    other_columns = [c for c in betas.columns if c not in first_columns]
    betas = betas[first_columns + other_columns].sort_values("rank").reset_index(drop=True)

    betas.to_parquet(PROCESSED_DIR / "betas_full_period.parquet", index=False)
    betas.to_csv(TABLES_DIR / "betas_full_period.csv", index=False)

    print("Firms estimated:", len(betas))
    print("Firms dropped (fewer than", MIN_MONTHS, "months):", n_dropped)
    print("Beta: mean, median, min, max:",
          round(betas["beta"].mean(), 3), round(betas["beta"].median(), 3),
          round(betas["beta"].min(), 3), round(betas["beta"].max(), 3))
    print("Alpha monthly: mean, median:",
          round(betas["alpha"].mean(), 5), round(betas["alpha"].median(), 5))
    print("Mean R2:", round(betas["r2"].mean(), 3))
    print("Mean SE beta (OLS, NW):",
          round(betas["se_beta"].mean(), 3), round(betas["se_beta_nw"].mean(), 3))
    print("Firms with |t(alpha)| > 2:", int((betas["t_alpha"].abs() > 2).sum()))
    print(betas[["ticker", "n_months", "alpha", "beta", "se_beta", "se_beta_nw", "r2"]]
          .head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
