"""
Build the sample for the CAPM test.

Step 1: select the 100 largest firms in December 1999 (by permco).
Step 2: keep one permno per firm (the biggest share class in December 1999).
Step 3: build excess returns for 2000-01 to 2024-12.

Outputs (in data/processed):
    universe_dec1999.parquet : one row per firm (100 rows)
    sample_returns.parquet   : one row per firm and month (long format)
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SELECTION_YYYYMM = 199912
START_YYYYMM = 200001
END_YYYYMM = 202412
N_FIRMS = 100


def load_crsp():
    crsp = pd.read_parquet(RAW_DIR / "crsp_monthly.parquet")
    needed = ["permno", "permco", "yyyymm", "mthret", "mthcap"]
    for col in needed:
        if col not in crsp.columns:
            raise ValueError("Column missing in crsp_monthly: " + col)
    crsp["yyyymm"] = crsp["yyyymm"].astype("int64")
    return crsp


def load_ff():
    ff = pd.read_parquet(RAW_DIR / "ff_factors_monthly.parquet")
    ff["yyyymm"] = ff["year"].astype("int64") * 100 + ff["month"].astype("int64")
    columns = ["yyyymm", "mktrf", "smb", "hml", "umd", "rf"]
    ff = ff[columns].copy()
    for col in ["mktrf", "smb", "hml", "umd", "rf"]:
        ff[col] = ff[col].astype("float64")
    return ff


def select_universe(crsp):
    """Top N firms by total market cap (sum over share classes) in December 1999."""
    dec = crsp[crsp["yyyymm"] == SELECTION_YYYYMM].copy()
    dec = dec.dropna(subset=["mthcap", "permco"])
    dec["mthcap"] = dec["mthcap"].astype("float64")

    # Firm size = sum of all share classes of the same permco
    firm_size = dec.groupby("permco")["mthcap"].sum().rename("firm_mktcap")
    top = firm_size.nlargest(N_FIRMS).reset_index()

    # Main share class = the permno with the biggest mthcap, fixed in December 1999
    dec_sorted = dec.sort_values("mthcap", ascending=False)
    main_class = dec_sorted.drop_duplicates(subset="permco", keep="first")
    main_class = main_class[["permco", "permno", "ticker", "issuernm"]]

    universe = top.merge(main_class, on="permco", how="left")
    universe["rank"] = range(1, len(universe) + 1)
    return universe


def build_returns(crsp, ff, universe):
    keep = universe[["permco", "permno"]]
    rets = crsp.merge(keep, on=["permco", "permno"], how="inner")
    rets = rets[(rets["yyyymm"] >= START_YYYYMM) & (rets["yyyymm"] <= END_YYYYMM)]
    rets = rets.merge(ff, on="yyyymm", how="left")

    rets["mthret"] = rets["mthret"].astype("float64")
    rets["ret_excess"] = rets["mthret"] - rets["rf"]

    columns = [
        "permco", "permno", "yyyymm", "mthret", "ret_excess",
        "mktrf", "smb", "hml", "umd", "rf", "mthcap",
    ]
    rets = rets[columns].sort_values(["permno", "yyyymm"]).reset_index(drop=True)
    return rets


def print_checks(universe, rets):
    n_firms = universe["permco"].nunique()
    print("Firms selected:", n_firms)
    if n_firms != N_FIRMS:
        print("WARNING: expected", N_FIRMS, "firms")

    n_ff_missing = rets["rf"].isna().sum()
    print("Rows with missing FF factors:", n_ff_missing)

    months_per_firm = rets.dropna(subset=["ret_excess"]).groupby("permno").size()
    print("Months per firm (min, median, max):",
          months_per_firm.min(), months_per_firm.median(), months_per_firm.max())

    full = (months_per_firm == 300).sum()
    short = (months_per_firm < 36).sum()
    print("Firms with all 300 months:", full)
    print("Firms with fewer than 36 months:", short)

    firms_per_month = rets.dropna(subset=["ret_excess"]).groupby("yyyymm").size()
    print("Firms with a return in 200001:", firms_per_month.loc[START_YYYYMM])
    print("Firms with a return in 202412:", firms_per_month.loc[END_YYYYMM])


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    crsp = load_crsp()
    ff = load_ff()

    universe = select_universe(crsp)
    rets = build_returns(crsp, ff, universe)

    universe.to_parquet(PROCESSED_DIR / "universe_dec1999.parquet", index=False)
    rets.to_parquet(PROCESSED_DIR / "sample_returns.parquet", index=False)

    print_checks(universe, rets)
    print("Top 10 firms:")
    print(universe.head(10)[["rank", "permco", "permno", "ticker", "firm_mktcap"]])


if __name__ == "__main__":
    main()