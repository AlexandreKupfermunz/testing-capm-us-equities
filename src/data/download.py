import sys
from pathlib import Path

import wrds

START_YYYYMM = 200001
END_YYYYMM = 202412

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def check_filter_values(db):
    """Affiche les valeurs distinctes des colonnes de filtre de msf_v2."""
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
    if test_mode:
        limit_clause = "LIMIT 1000"
    else:
        limit_clause = ""

    query = f"""
        SELECT permno, yyyymm, mthcaldt, mthret, mthcap,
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


def main():
    test_mode = "--test" in sys.argv
    check_values = "--check" in sys.argv

    db = wrds.Connection(wrds_username="alexandrekup")

    if check_values:
        check_filter_values(db)
        db.close()
        return

    download_ff_factors(db)
    download_crsp(db, test_mode)
    db.close()


if __name__ == "__main__":
    main()