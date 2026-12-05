"""
Value effect: are CAPM alphas related to book-to-market?

    alpha(i) = c0 + c1 * x(i) + u(i),   x = BM or log(BM)

Alphas: full-period time-series regressions (monthly, 2000-2024).
BM: December 1999. Standard errors: classic OLS and robust (HC1).
"""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"


def run_regression(data, x_name, sample_name):
    y = data["alpha"].to_numpy(dtype="float64")
    x = sm.add_constant(data[x_name].to_numpy(dtype="float64"))
    model = sm.OLS(y, x)
    res_ols = model.fit()
    res_robust = model.fit(cov_type="HC1")

    return {
        "sample": sample_name,
        "x": x_name,
        "n_firms": len(data),
        "c0": res_ols.params[0],
        "c1": res_ols.params[1],
        "t_c1_ols": res_ols.tvalues[1],
        "t_c1_robust": res_robust.tvalues[1],
        "p_c1_robust": res_robust.pvalues[1],
        "r2": res_ols.rsquared,
    }


def main():
    betas = pd.read_parquet(PROCESSED_DIR / "betas_full_period.parquet")
    value = pd.read_parquet(PROCESSED_DIR / "book_to_market.parquet")

    data = betas[["permno", "ticker", "n_months", "alpha", "t_alpha", "beta"]].merge(
        value[["permno", "bm", "log_bm"]], on="permno", how="left", validate="one_to_one")
    data = data.dropna(subset=["bm", "alpha"])

    without_brk = data[data["ticker"] != "BRK"]
    # Added after looking at the plot: the two lowest-BM internet firms
    without_internet = data[~data["ticker"].isin(["ICGE", "CMGI"])]
    full_history = data[data["n_months"] == 300]

    samples = [("all", data), ("without_BRK", without_brk),
               ("without_ICGE_CMGI", without_internet), ("300_months", full_history)]

    rows = []
    for sample_name, sample in samples:
        for x_name in ["bm", "log_bm"]:
            rows.append(run_regression(sample, x_name, sample_name))
    results = pd.DataFrame(rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(TABLES_DIR / "alpha_bm.csv", index=False)
    results.to_csv(TABLES_DIR / "alpha_bm_regressions.csv", index=False)

    print("c0 and c1 are in monthly decimal units")
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()