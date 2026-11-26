"""Downloads daily OHLC prices from Yahoo Finance for the development, holdout and fresh stock sets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

TICKERS = """
AAPL MSFT AMZN GOOGL NVDA ORCL IBM INTC CSCO QCOM TXN ADBE CRM AMD MU AMAT KLAC LRCX ADI MCHP HPQ
JPM BAC C WFC GS MS AXP USB PNC BK SCHW BLK MET PRU AIG ALL TRV CB MMC AON SPGI MCO
JNJ PFE MRK ABT UNH CI HUM AMGN GILD BMY LLY MDT TMO DHR SYK BDX CVS
XOM CVX COP EOG SLB OXY HAL DVN APA
PG KO PEP WMT COST HD LOW TGT MCD SBUX NKE KMB CL GIS HSY MO DIS CMCSA
BA CAT DE GE HON MMM LMT RTX GD NOC UNP CSX NSC UPS FDX EMR ETN ITW PH ROK
NEM FCX APD ECL SHW PPG NUE DUK SO D AEP EXC NEE SRE ED XEL T VZ EBAY BAX
""".split()


HOLDOUT = """
ADSK AKAM APH CDNS CTSH EA FFIV GLW IT MSI NTAP PAYX ADP SNPS STX TER TYL VRSN WDC ZBRA INTU FICO JKHY
AFL AJG BEN CINF CMA FITB HBAN HIG IVZ KEY L MTB NTRS PFG PGR RF RJF STT TROW UNM WRB ZION CME NDAQ AIZ BRO
A BIIB BSX CAH COO CRL DGX DVA EW HOLX HSIC IDXX ISRG LH MCK MTD RMD STE TFX UHS VRTX WAT ZBH REGN INCY BIO WST
AZO BBY CCL CLX CPB DHI DRI EL F GPC GRMN HAS HRL HST K KR LEN MAR MAS MGM MHK MKC NVR ORLY PHM POOL RCL RL ROST
SJM SYY TAP TJX TSCO TSN VFC WHR YUM KMX BWA
AME AOS CHRW CMI CTAS DOV EFX EXPD FAST GWW IEX J JBHT LHX LUV ODFL PCAR PNR PWR RHI ROL ROP RSG SNA SWK TXT URI WAB WM
ALB AVY BALL EMN IFF IP MLM MOS PKG SEE VMC WY EQT VLO WMB OKE
AEE AES ATO CMS CNP DTE ES ETR FE LNT NI NRG PCG PEG PNW PPL WEC
AMT ARE AVB BXP EQR ESS FRT IRM KIM MAA O PLD PSA REG SPG UDR VTR WELL
""".split()


FRESH_LIST = "results_phase_confirmation/candidates.csv"


def download_list(tickers: list[str], start: str, end: str | None, batch: int = 100, attempts: int = 3,
                  pause: float = 20.0) -> tuple[pd.DataFrame, list[str]]:
    import yfinance as yf

    frames: dict[str, pd.DataFrame] = {}
    missing = list(tickers)
    for attempt in range(1, attempts + 1):
        failed: list[str] = []
        for i in range(0, len(missing), batch):
            chunk = missing[i : i + batch]
            try:
                raw = yf.download(chunk, start=start, end=end, auto_adjust=True, group_by="ticker",
                                  progress=False, threads=True)
            except Exception as e:
                print(f"  attempt {attempt}, batch {i // batch + 1}: {type(e).__name__}: {e}")
                failed += chunk
                continue
            have = set(raw.columns.get_level_values(0)) if len(raw) else set()
            for t in chunk:
                df = raw[t].dropna(how="all") if t in have else None
                if df is None or df.empty:
                    failed.append(t)
                    continue
                df = df.reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                df["Name"] = t
                frames[t] = df[["date", "open", "high", "low", "close", "volume", "Name"]]
        print(f"  attempt {attempt}: downloaded {len(frames)} / {len(tickers)}, no data {len(failed)}")
        missing = failed
        if not missing:
            break
        if attempt < attempts:
            time.sleep(pause)
    out = pd.concat([frames[t] for t in tickers if t in frames], ignore_index=True)
    return out, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None, help="end (exclusive), e.g. 2026-11-11 → last session 2026-11-10")
    ap.add_argument("--file", default="market_data/sp_large.csv")
    ap.add_argument("--set", choices=("development", "holdout", "fresh"), default="development", dest="set_",
                    help="holdout = the HOLDOUT stocks; fresh = the list from --list (disjoint from both)")
    ap.add_argument("--list", default=FRESH_LIST, dest="list_", help="CSV with a ticker column (for --set fresh)")
    a = ap.parse_args()
    assert not set(HOLDOUT) & set(TICKERS), "the sets must be disjoint"
    if a.set_ == "fresh":
        tickers = pd.read_csv(a.list_)["ticker"].astype(str).tolist()
        assert not set(tickers) & (set(TICKERS) | set(HOLDOUT)), "the fresh set must be disjoint from A and B"
    else:
        tickers = TICKERS if a.set_ == "development" else HOLDOUT
    out, missing = download_list(tickers, a.start, a.end)
    Path(a.file).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.file, index=False, float_format="%.10g")
    if missing:
        Path(a.file).with_suffix(".missing.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(f"{out['Name'].nunique()} stocks, {len(out)} rows, {out['date'].min()} – {out['date'].max()} → {a.file}"
          + (f"; no data: {len(missing)} ({' '.join(missing[:20])}{' …' if len(missing) > 20 else ''})" if missing else ""))


if __name__ == "__main__":
    main()
