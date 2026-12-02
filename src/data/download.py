import sys
from pathlib import Path

import wrds

# Selection month: December 1999 (used only to rank the 100 largest stocks).
# The study period is 300 months: January 2000 to December 2024.
START_YYYYMM = 199912
END_YYYYMM = 202412

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def check_filter_values(db):
    """Print the distinct values of the msf_v2 filter columns."""
    columns = [
        "sharetype",
        "securitytype",
        "securitysubtype",
        "usincflg",
        "issuertype",
        "primaryexch",
        "conditionaltype",
        "tradingstatusflg",
    ]
    for col in columns:
        query = f"""
            SELECT {col}, COUNT(*) AS n
            FROM crsp.msf_v2
            WHERE yyyymm BETWEEN {START_YYYYMM} AND {END_YYYYMM}
            GROUP BY {col}
            ORDER BY n DESC
            LIMIT 15
        """
        print(f"--- {col} ---")
        print(db.raw_sql(query))


def download_ff_factors(db):
    """Download the monthly Fama-French factors (in decimals, not in %)."""
    query = f"""
        SELECT date, year, month, mktrf, smb, hml, umd, rf
        FROM ff.factors_monthly
        WHERE date BETWEEN '2000-01-01' AND '2024-12-31'
        ORDER BY date
    """
    df = db.raw_sql(query, date_cols=["date"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_DIR / "ff_factors_monthly.parquet")
    print("FF factors:", df.shape)
    print("Moyenne de rf:", df["rf"].mean())
    return df


def download_crsp(db, test_mode):
    """
    Download monthly CRSP stock returns (CIZ format, msf_v2).
    Filters: common shares of U.S. companies listed on NYSE, AMEX or Nasdaq.
    """
    if test_mode:
        limit_clause = "LIMIT 1000"
    else:
        limit_clause = ""

    query = f"""
        SELECT permno, permco, yyyymm, mthcaldt, mthret, mthcap,
               mthprc, shrout, ticker, issuernm, siccd
        FROM crsp.msf_v2
        WHERE yyyymm BETWEEN {START_YYYYMM} AND {END_YYYYMM}
          AND sharetype = 'NS'
          AND securitytype = 'EQTY'
          AND securitysubtype = 'COM'
          AND usincflg = 'Y'
          AND issuertype IN ('ACOR', 'CORP')
          AND primaryexch IN ('N', 'A', 'Q')
          AND conditionaltype IN ('RW', 'NW')
          AND tradingstatusflg = 'A'
        {limit_clause}
    """
    df = db.raw_sql(query, date_cols=["mthcaldt"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if test_mode:
        file_name = "crsp_monthly_test.parquet"
    else:
        file_name = "crsp_monthly.parquet"
    df.to_parquet(RAW_DIR / file_name)

    print("CRSP shape:", df.shape)
    print("Part de mthret manquants:", df["mthret"].isna().mean())
    print("Nombre de permno:", df["permno"].nunique())
    return df

# Fama-French rule: January-June 2000 uses the fiscal year that ended in 1998.
# A "1998" fiscal year can end as early as January 1998, so we start on 1998-01-01.
COMPUSTAT_START = "1998-01-01"
COMPUSTAT_END = "2024-12-31"

# Compustat reports these columns in millions of $.
MONEY_COLS = ["seq", "ceq", "at", "lt", "txditc", "pstkrv", "pstkl", "pstk"]


def download_compustat(db, test=False):
    """
    Download annual balance sheet data from comp.funda.
    Amounts are converted to THOUSANDS of $ to match the unit of mthcap (CRSP).
    """
    sql = f"""
        SELECT gvkey, datadate, fyear, fyr, curcd,
               seq, ceq, at, lt, txditc, pstkrv, pstkl, pstk
        FROM comp.funda
        WHERE indfmt = 'INDL'
          AND datafmt = 'STD'
          AND popsrc = 'D'
          AND consol = 'C'
          AND datadate BETWEEN '{COMPUSTAT_START}' AND '{COMPUSTAT_END}'
        ORDER BY gvkey, datadate
    """
    if test:
        sql = sql + " LIMIT 1000"

    # date_cols turns datadate into a real pandas date (not a string).
    df = db.raw_sql(sql, date_cols=["datadate"])

    # Unit conversion: millions of $ -> thousands of $.
    for col in MONEY_COLS:
        df[col] = df[col] * 1000

    print(f"Compustat : {len(df):,} lignes, {df['gvkey'].nunique():,} gvkey")
    print(f"datadate de {df['datadate'].min().date()} à {df['datadate'].max().date()}")
    print("Devises (curcd) :")
    print(df["curcd"].value_counts(dropna=False).to_string())
    print(f"seq manquant : {df['seq'].isna().mean():.1%}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if test:
        file_name = "compustat_funda_test.parquet"
    else:
        file_name = "compustat_funda.parquet"
    df.to_parquet(RAW_DIR / file_name, index=False)
    print(f"Sauvegardé : {RAW_DIR / file_name}")

    return df


def download_ccm_link(db, test=False):
    """
    Download the CRSP-Compustat link table (gvkey <-> permno).
    A missing linkenddt (NaT) means the link is still active. We keep it raw here.
    """
    sql = """
        SELECT gvkey, lpermno AS permno, linktype, linkprim, linkdt, linkenddt
        FROM crsp.ccmxpf_lnkhist
        WHERE linktype IN ('LU', 'LC')
          AND linkprim IN ('P', 'C')
        ORDER BY gvkey, linkdt
    """
    if test:
        sql = sql + " LIMIT 1000"

    df = db.raw_sql(sql, date_cols=["linkdt", "linkenddt"])

    # permno comes as a float. Convert it to int to merge with CRSP.
    n_missing = df["permno"].isna().sum()
    if n_missing > 0:
        print(f"Attention : {n_missing} liens sans permno, supprimés.")
        df = df.dropna(subset=["permno"])
    else:
        print("Tous les liens ont un permno.")
    df["permno"] = df["permno"].astype(int)

    print(f"CCM : {len(df):,} liens, {df['gvkey'].nunique():,} gvkey, {df['permno'].nunique():,} permno")
    print(f"Liens encore actifs (linkenddt manquant) : {df['linkenddt'].isna().sum():,}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if test:
        file_name = "ccm_link_test.parquet"
    else:
        file_name = "ccm_link.parquet"
    df.to_parquet(RAW_DIR / file_name, index=False)
    print(f"Sauvegardé : {RAW_DIR / file_name}")

    return df

def main():
    test_mode = "--test" in sys.argv
    check_values = "--check" in sys.argv

    print("Connexion...")
    db = wrds.Connection(wrds_username="alexandrekup")
    print("Connecté.")

    if check_values:
        check_filter_values(db)
        db.close()
        return

    #download_ff_factors(db)
    download_crsp(db, test_mode)
    #download_compustat(db, test=test_mode)
    #download_ccm_link(db, test=test_mode)

    db.close()

if __name__ == "__main__":
    main()