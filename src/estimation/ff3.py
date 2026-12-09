"""
Fama-French 3 factors and the value effect.

1. Stock level: CAPM and FF3 time-series regressions (full period).
2. FF3 alphas and HML loadings against log(BM) (December 1999).
3. Five portfolios sorted on BM (December 1999, equal-weighted, formed once):
   joint F test of the alphas (GRS) for CAPM and for FF3.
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
N_PORTFOLIOS = 5


def time_series(y, factors):
    """OLS of y on factors."""
    x = sm.add_constant(factors)
    res = sm.OLS(y, x).fit()
    return res


def stock_regressions(sample, bm):
    rows = []
    for permno, firm in sample.groupby("permno"):
        if len(firm) < MIN_MONTHS:
            continue
        y = firm["ret_excess"].to_numpy(dtype="float64")
        capm = time_series(y, firm[["mktrf"]].to_numpy(dtype="float64"))
        ff3 = time_series(y, firm[["mktrf", "smb", "hml"]].to_numpy(dtype="float64"))
        rows.append({
            "permno": permno,
            "n_months": len(firm),
            "alpha_capm": capm.params[0],
            "alpha_ff3": ff3.params[0],
            "t_alpha_ff3": ff3.tvalues[0],
            "b_mkt": ff3.params[1],
            "s_smb": ff3.params[2],
            "h_hml": ff3.params[3],
            "r2_capm": capm.rsquared,
            "r2_ff3": ff3.rsquared,
        })
    result = pd.DataFrame(rows)
    info = bm[["permno", "ticker", "bm", "log_bm"]]
    return result.merge(info, on="permno", how="left")


def slope_on_log_bm(data, y_name, label):
    data = data.dropna(subset=["log_bm", y_name])
    x = sm.add_constant(data["log_bm"].to_numpy(dtype="float64"))
    model = sm.OLS(data[y_name].to_numpy(dtype="float64"), x)
    res_ols = model.fit()
    res_robust = model.fit(cov_type="HC1")
    return {
        "dependent": label,
        "n_firms": len(data),
        "c0": res_ols.params[0],
        "c1": res_ols.params[1],
        "t_c1_ols": res_ols.tvalues[1],
        "t_c1_robust": res_robust.tvalues[1],
        "r2": res_ols.rsquared,
    }


def grs_test(returns, factors):
    """
    GRS F test that all alphas are zero.
    returns: T x N excess returns, factors: T x K.
    """
    t_obs, n_assets = returns.shape
    k = factors.shape[1]
    x = sm.add_constant(factors)
    coef = np.linalg.lstsq(x, returns, rcond=None)[0]
    alphas = coef[0, :]
    resid = returns - x @ coef
    sigma = resid.T @ resid / t_obs
    f_mean = factors.mean(axis=0)
    f_cov = np.atleast_2d(np.cov(factors, rowvar=False, ddof=0))
    quad_alpha = alphas @ np.linalg.solve(sigma, alphas)
    quad_factor = f_mean @ np.linalg.solve(f_cov, f_mean)
    f_stat = (t_obs - n_assets - k) / n_assets * quad_alpha / (1.0 + quad_factor)
    df1 = n_assets
    df2 = t_obs - n_assets - k
    p_value = 1.0 - stats.f.cdf(f_stat, df1, df2)
    return f_stat, df1, df2, p_value, alphas


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(PROCESSED_DIR / "sample_returns.parquet")
    sample = sample.dropna(subset=["ret_excess", "mktrf", "smb", "hml"])
    bm = pd.read_parquet(PROCESSED_DIR / "book_to_market.parquet")

    # 1. Stock level
    stocks = stock_regressions(sample, bm)
    stocks.to_csv(TABLES_DIR / "ff3_stocks.csv", index=False)

    mean_abs_capm = stocks["alpha_capm"].abs().mean()
    mean_abs_ff3 = stocks["alpha_ff3"].abs().mean()
    n_sig = int((stocks["t_alpha_ff3"].abs() > 2).sum())
    print("Stocks:", len(stocks))
    print("Mean |alpha| monthly: CAPM", round(mean_abs_capm, 5), " FF3", round(mean_abs_ff3, 5))
    print("FF3 alphas with |t| > 2:", n_sig)
    print("Mean R2: CAPM", round(stocks["r2_capm"].mean(), 3), " FF3", round(stocks["r2_ff3"].mean(), 3))

    # 2. Slopes on log(BM)
    rows = [
        slope_on_log_bm(stocks, "alpha_capm", "alpha CAPM"),
        slope_on_log_bm(stocks, "alpha_ff3", "alpha FF3"),
        slope_on_log_bm(stocks, "h_hml", "HML loading"),
        slope_on_log_bm(stocks, "s_smb", "SMB loading"),
    ]
    slopes = pd.DataFrame(rows)
    slopes.to_csv(TABLES_DIR / "ff3_slopes.csv", index=False)
    print("\nRegressions on log(BM):")
    print(slopes.round(5).to_string(index=False))

    # 3. Portfolios sorted on BM
    ranked = bm.dropna(subset=["bm"]).copy()
    ranked["bm_group"] = pd.qcut(ranked["bm"], N_PORTFOLIOS, labels=False) + 1
    members = ranked[ranked["permno"].isin(stocks["permno"])][["permno", "bm", "bm_group"]]
    merged = sample.merge(members, on="permno", how="inner")

    port = merged.groupby(["yyyymm", "bm_group"])["ret_excess"].mean().unstack("bm_group")
    factors = sample.drop_duplicates("yyyymm").set_index("yyyymm")[["mktrf", "smb", "hml"]]
    factors = factors.loc[port.index]
    n_months = port.notna().all(axis=1).sum()
    print("\nPortfolio months with all groups:", int(n_months), "of", len(port))
    port = port.dropna()
    factors = factors.loc[port.index]

    returns = port.to_numpy(dtype="float64")
    f_capm = factors[["mktrf"]].to_numpy(dtype="float64")
    f_ff3 = factors[["mktrf", "smb", "hml"]].to_numpy(dtype="float64")

    out_rows = []
    summary = []
    for model_name, f in [("CAPM", f_capm), ("FF3", f_ff3)]:
        f_stat, df1, df2, p_value, alphas = grs_test(returns, f)
        summary.append({"model": model_name, "f_stat": f_stat, "df1": df1, "df2": df2,
                        "p_value": p_value, "mean_abs_alpha": np.abs(alphas).mean()})
        for j, group in enumerate(port.columns):
            res = time_series(returns[:, j], f)
            row = {"model": model_name, "bm_group": int(group),
                   "alpha": res.params[0], "t_alpha": res.tvalues[0], "r2": res.rsquared}
            if model_name == "FF3":
                row["h_hml"] = res.params[3]
                row["s_smb"] = res.params[2]
            out_rows.append(row)

    pd.DataFrame(out_rows).to_csv(TABLES_DIR / "ff3_portfolios.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES_DIR / "ff3_grs.csv", index=False)

    print("\nBM groups: firms per group and mean BM")
    print(members.groupby("bm_group")["bm"].agg(["count", "mean"]).round(3).to_string())
    print("\nPortfolio alphas (monthly):")
    print(pd.DataFrame(out_rows).round(4).to_string(index=False))
    print("\nJoint F test of alphas:")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()