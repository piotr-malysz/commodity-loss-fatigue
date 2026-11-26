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


def pobierz_vix(od: str, do: str | None, plik: str) -> None:
    import yfinance as yf

    raw = yf.download("^VIX", start=od, end=do, auto_adjust=False, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    out = close.dropna().rename("close").rename_axis("date").reset_index()
    Path(plik).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(plik, index=False)
    print(f"VIX: {len(out)} sesji, {out['date'].min()} – {out['date'].max()} → {plik}")


FRESH_LIST = "wyniki_faza_potwierdzenie/kandydaci.csv"


def pobierz_liste(tickers: list[str], od: str, do: str | None, partia: int = 100, proby: int = 3,
                  pauza: float = 20.0) -> tuple[pd.DataFrame, list[str]]:
    import yfinance as yf

    frames: dict[str, pd.DataFrame] = {}
    brak = list(tickers)
    for proba in range(1, proby + 1):
        nowe: list[str] = []
        for i in range(0, len(brak), partia):
            chunk = brak[i : i + partia]
            try:
                raw = yf.download(chunk, start=od, end=do, auto_adjust=True, group_by="ticker",
                                  progress=False, threads=True)
            except Exception as e:
                print(f"  próba {proba}, partia {i // partia + 1}: {type(e).__name__}: {e}")
                nowe += chunk
                continue
            have = set(raw.columns.get_level_values(0)) if len(raw) else set()
            for t in chunk:
                df = raw[t].dropna(how="all") if t in have else None
                if df is None or df.empty:
                    nowe.append(t)
                    continue
                df = df.reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                df["Name"] = t
                frames[t] = df[["date", "open", "high", "low", "close", "volume", "Name"]]
        print(f"  próba {proba}: pobrano {len(frames)} / {len(tickers)}, bez danych {len(nowe)}")
        brak = nowe
        if not brak:
            break
        if proba < proby:
            time.sleep(pauza)
    out = pd.concat([frames[t] for t in tickers if t in frames], ignore_index=True)
    return out, brak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--od", default="2005-01-01")
    ap.add_argument("--do", default=None, help="koniec (wyłącznie), np. 2026-11-11 → ostatnia sesja 2026-11-10")
    ap.add_argument("--plik", default="dane_rynkowe/sp_large.csv")
    ap.add_argument("--vix", default="dane_rynkowe/vix.csv", help="plik na VIX (pusty napis = pomiń)")
    ap.add_argument("--tylko-vix", action="store_true", dest="tylko_vix")
    ap.add_argument("--zestaw", choices=("rozwojowy", "potwierdzajacy", "swiezy"), default="rozwojowy",
                    help="potwierdzajacy = spółki HOLDOUT; swiezy = lista z --lista (rozłączna z oboma)")
    ap.add_argument("--lista", default=FRESH_LIST, help="CSV z kolumną ticker (dla --zestaw swiezy)")
    a = ap.parse_args()
    if a.vix:
        pobierz_vix(a.od, a.do, a.vix)
    if a.tylko_vix:
        return
    assert not set(HOLDOUT) & set(TICKERS), "zbiory muszą być rozłączne"
    if a.zestaw == "swiezy":
        tickers = pd.read_csv(a.lista)["ticker"].astype(str).tolist()
        assert not set(tickers) & (set(TICKERS) | set(HOLDOUT)), "zbiór świeży musi być rozłączny z A i B"
    else:
        tickers = TICKERS if a.zestaw == "rozwojowy" else HOLDOUT
    out, brak = pobierz_liste(tickers, a.od, a.do)
    Path(a.plik).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.plik, index=False, float_format="%.10g")
    if brak:
        Path(a.plik).with_suffix(".brak.txt").write_text("\n".join(brak) + "\n", encoding="utf-8")
    print(f"{out['Name'].nunique()} spółek, {len(out)} wierszy, {out['date'].min()} – {out['date'].max()} → {a.plik}"
          + (f"; bez danych: {len(brak)} ({' '.join(brak[:20])}{' …' if len(brak) > 20 else ''})" if brak else ""))


if __name__ == "__main__":
    main()
