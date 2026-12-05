"""
Book-to-market in December 1999 for the 89 firms.

    BM(i) = book equity (last fiscal year ended by June 1999)
            / firm market cap (December 1999)

Both are in thousands of $ (download.py already converts Compustat).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

SELECTION_DATE = pd.Timestamp("1999-12-31")
FIRST_DATADATE = pd.Timestamp("1998-01-01")
LAST_DATADATE = pd.Timestamp("1999-06-30")   # 6-month lag: no look-ahead


def valid_links(ccm):
    """CCM links that are valid on the selection date."""
    started = ccm["linkdt"] <= SELECTION_DATE
    not_ended = ccm["linkenddt"].isna() | (ccm["linkenddt"] >= SELECTION_DATE)
    right_type = ccm["linktype"].isin(["LU", "LC"])
    primary = ccm["linkprim"].isin(["P", "C"])
    return ccm[started & not_ended & right_type & primary]


def book_equity(row):
    """Fama-French book equity, in thousands of $."""
    # 1. Stockholders' equity
    if pd.notna(row["seq"]):
        equity = row["seq"]
    elif pd.notna(row["ceq"]) and pd.notna(row["pstk"]):
        equity = row["ceq"] + row["pstk"]
    elif pd.notna(row["at"]) and pd.notna(row["lt"]):
        equity = row["at"] - row["lt"]
    else:
        return np.nan

    # 2. Deferred taxes (0 if missing)
    if pd.notna(row["txditc"]):
        deferred_tax = row["txditc"]
    else:
        deferred_tax = 0.0

    # 3. Preferred stock: redemption, else liquidation, else par value
    if pd.notna(row["pstkrv"]):
        preferred = row["pstkrv"]
    elif pd.notna(row["pstkl"]):
        preferred = row["pstkl"]
    elif pd.notna(row["pstk"]):
        preferred = row["pstk"]
    else:
        preferred = 0.0

    return float(equity + deferred_tax - preferred)


def latest_accounts(funda):
    """For each gvkey, the last usable fiscal year before the cut-off."""
    in_window = (funda["datadate"] >= FIRST_DATADATE) & (funda["datadate"] <= LAST_DATADATE)
    data = funda[in_window & (funda["curcd"] == "USD")].copy()
    data["book_equity"] = data.apply(book_equity, axis=1)
    data = data.dropna(subset=["book_equity"])
    data = data.sort_values(["gvkey", "datadate"])
    return data.groupby("gvkey").tail(1)


def main():
    betas = pd.read_parquet(PROCESSED_DIR / "betas_full_period.parquet")
    ccm = pd.read_parquet(RAW_DIR / "ccm_link.parquet")
    funda = pd.read_parquet(RAW_DIR / "compustat_funda.parquet")

    firms = betas[["permno", "ticker", "issuernm", "firm_mktcap"]]

    links = valid_links(ccm)[["permno", "gvkey"]]
    merged = firms.merge(links, on="permno", how="left", validate="one_to_one")

    accounts = latest_accounts(funda)[["gvkey", "datadate", "seq", "txditc", "book_equity"]]
    merged = merged.merge(accounts, on="gvkey", how="left")

    merged["bm"] = np.nan
    merged["log_bm"] = np.nan
    positive = merged["book_equity"] > 0
    merged.loc[positive, "bm"] = merged.loc[positive, "book_equity"] / merged.loc[positive, "firm_mktcap"]
    merged.loc[positive, "log_bm"] = np.log(merged.loc[positive, "bm"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(PROCESSED_DIR / "book_to_market.parquet", index=False)
    merged.to_csv(TABLES_DIR / "book_to_market.csv", index=False)

    print("Firms:", len(merged))
    print("Without CCM link:", merged.loc[merged["gvkey"].isna(), "ticker"].tolist())
    no_accounts = merged["gvkey"].notna() & merged["book_equity"].isna()
    print("Linked but no accounts:", merged.loc[no_accounts, "ticker"].tolist())
    print("Negative or zero book equity:", merged.loc[merged["book_equity"] <= 0, "ticker"].tolist())
    print("Firms with BM:", int(merged["bm"].notna().sum()))
    print(merged["bm"].describe().round(3).to_string())
    print("\nMSFT check:")
    print(merged[merged["ticker"] == "MSFT"].T.to_string())
    ordered = merged.dropna(subset=["bm"]).sort_values("bm")
    columns = ["ticker", "datadate", "book_equity", "firm_mktcap", "bm"]
    print("\nLowest BM:\n", ordered[columns].head(5).to_string(index=False))
    print("\nHighest BM:\n", ordered[columns].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()