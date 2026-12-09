"""
Robustness to the minimum number of months (MIN_MONTHS = 24, 36, 60).

For each threshold we redo, on the same sample of 100 firms:
    1. number of firms kept
    2. distribution of the time-series betas
    3. naive cross-sectional regression: mean_excess_ret(i) = g0 + g1 * beta(i) + u(i)
       (classic OLS standard errors, as in cross_section.py, model 1)
    4. slope of CAPM alphas on log(BM) and on BM (robust HC1 standard errors,
       as in alpha_value.py)

MIN_MONTHS = 36 is the baseline: its numbers must match the main results.

Outputs:
    results/tables/robustness_min_months.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

THRESHOLDS = [24, 36, 60]


def market_premium(sample):
    """Average monthly market excess return, each month counted once."""
    months = sample[["yyyymm", "mktrf"]].dropna().drop_duplicates(subset="yyyymm")
    return float(months["mktrf"].astype("float64").mean())


def firm_regressions(sample, min_months):
    """CAPM time-series regression of each firm with at least min_months months."""
    rows = []
    for permno, firm_data in sample.groupby("permno"):
        if len(firm_data) < min_months:
            continue
        y = firm_data["ret_excess"].to_numpy(dtype="float64")
        x = sm.add_constant(firm_data["mktrf"].to_numpy(dtype="float64"))
        res = sm.OLS(y, x).fit()
        rows.append({
            "permno": permno,
            "n_months": len(y),
            "alpha": res.params[0],
            "beta": res.params[1],
            "se_beta": res.bse[1],
            "r2": res.rsquared,
            "mean_excess_ret": float(np.mean(y)),
        })
    return pd.DataFrame(rows)


def naive_cross_section(betas, premium):
    y = betas["mean_excess_ret"].to_numpy(dtype="float64")
    x = sm.add_constant(betas["beta"].to_numpy(dtype="float64"))
    res = sm.OLS(y, x).fit()
    return {
        "g0": res.params[0],
        "t_g0": res.tvalues[0],
        "g1": res.params[1],
        "t_g1": res.tvalues[1],
        "t_g1_vs_premium": (res.params[1] - premium) / res.bse[1],
        "premium": premium,
        "r2_cs": res.rsquared,
    }


def alpha_slope(data, x_name):
    y = data["alpha"].to_numpy(dtype="float64")
    x = sm.add_constant(data[x_name].to_numpy(dtype="float64"))
    res = sm.OLS(y, x).fit(cov_type="HC1")
    return res.params[1], res.tvalues[1], res.rsquared, len(data)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    sample = sample.dropna(subset=["ret_excess", "mktrf"])
    value = pd.read_parquet(PROCESSED_DIR / "book_to_market.parquet")
    premium = market_premium(sample)

    rows = []
    for min_months in THRESHOLDS:
        betas = firm_regressions(sample, min_months)
        row = {"min_months": min_months, "n_firms": len(betas)}

        row["beta_mean"] = betas["beta"].mean()
        row["beta_sd"] = betas["beta"].std()
        row["beta_min"] = betas["beta"].min()
        row["beta_p25"] = betas["beta"].quantile(0.25)
        row["beta_median"] = betas["beta"].median()
        row["beta_p75"] = betas["beta"].quantile(0.75)
        row["beta_max"] = betas["beta"].max()
        row["mean_se_beta"] = betas["se_beta"].mean()
        row["mean_r2"] = betas["r2"].mean()

        row.update(naive_cross_section(betas, premium))

        merged = betas.merge(value[["permno", "bm", "log_bm"]], on="permno", how="left")
        merged = merged.dropna(subset=["bm", "log_bm"])
        c1_log, t_log, r2_log, n_bm = alpha_slope(merged, "log_bm")
        c1_bm, t_bm, r2_bm, n_bm2 = alpha_slope(merged, "bm")
        row["n_firms_bm"] = n_bm
        row["c1_log_bm"] = c1_log
        row["t_c1_log_bm"] = t_log
        row["r2_log_bm"] = r2_log
        row["c1_bm"] = c1_bm
        row["t_c1_bm"] = t_bm
        row["r2_bm"] = r2_bm
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "robustness_min_months.csv", index=False)

    print("Market premium (monthly, full period):", round(premium, 5))
    print(table.round(4).T.to_string(header=[str(t) for t in THRESHOLDS]))
    print("Check: the MIN_MONTHS = 36 column must match cross_section_naive.csv "
          "and alpha_bm_regressions.csv (all, log_bm: 0.0012, t = 1.65, N = 87).")


if __name__ == "__main__":
    main()
