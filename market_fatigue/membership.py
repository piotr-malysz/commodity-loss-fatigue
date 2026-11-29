"""Point-in-time index membership, against survivorship and look-ahead in the choice of stocks.

The development and confirmation sets are drawn from today's index constituents. A stock that joined the S&P 500
in 2015 after a long rise is then in the sample in 2006 as well, and the stocks that fell out of the index, often
after the deepest drawdowns, are missing. This module keeps each stock only on the days on which it was an index
member, so a rerun on the filtered file measures what an investor could have known at the time.

Membership file: CSV with one row per date on which the composition changed, columns `date` and `tickers`
(comma-separated constituents valid from that date on), as in the public S&P 500 history of fja05680/sp500. A long
format with columns `date, ticker` (one row per member and date) is also accepted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_membership(path: str | Path) -> pd.DataFrame:
    """Returns a long frame (date, ticker) of index compositions, sorted by date."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "tickers" in df.columns:
        rows = [(d, t.strip()) for d, ts in zip(df["date"], df["tickers"].astype(str)) for t in ts.split(",") if t.strip()]
        df = pd.DataFrame(rows, columns=["date", "ticker"])
    elif not {"date", "ticker"} <= set(df.columns):
        raise ValueError("membership file needs columns date,tickers or date,ticker")
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    return df.sort_values("date").reset_index(drop=True)


def membership_mask(dates: pd.DatetimeIndex, tickers, membership: pd.DataFrame) -> np.ndarray:
    """Boolean (dates x tickers) array: True where the ticker belonged to the latest composition on or before the date.

    Dates before the first composition in the file are False, so nothing enters the sample before it can be checked."""
    tickers = [str(t).upper().replace(".", "-") for t in tickers]
    col = {t: j for j, t in enumerate(tickers)}
    snaps = sorted(membership["date"].unique())
    members = membership.groupby("date")["ticker"].apply(set)
    out = np.zeros((len(dates), len(tickers)), bool)
    pos = np.searchsorted(np.asarray(snaps, dtype="datetime64[ns]"), np.asarray(dates, dtype="datetime64[ns]"), side="right") - 1
    for k, snap in enumerate(snaps):
        rows = np.flatnonzero(pos == k)
        if rows.size == 0:
            continue
        cols = [col[t] for t in members[snap] if t in col]
        if cols:
            out[np.ix_(rows, cols)] = True
    return out


def filter_csv(csv_in: str | Path, membership_path: str | Path, csv_out: str | Path) -> dict[str, float]:
    """Writes a copy of a long price CSV (date, ticker/Name, OHLC) keeping only rows where the stock was a member."""
    df = pd.read_csv(csv_in)
    lower = {c: str(c).strip().lower() for c in df.columns}
    tcol = next(c for c, lc in lower.items() if lc in ("ticker", "name", "symbol"))
    dcol = next(c for c, lc in lower.items() if lc == "date")
    dates = pd.to_datetime(df[dcol])
    m = load_membership(membership_path)
    tick = df[tcol].astype(str).str.upper().str.replace(".", "-", regex=False)
    uniq_dates = pd.DatetimeIndex(sorted(dates.unique()))
    uniq_ticks = sorted(tick.unique())
    mask = membership_mask(uniq_dates, uniq_ticks, m)
    keep = mask[uniq_dates.get_indexer(dates), pd.Index(uniq_ticks).get_indexer(tick)]
    df[keep].to_csv(csv_out, index=False)
    never = sorted(set(uniq_ticks) - {t for t, any_ in zip(uniq_ticks, mask.any(axis=0)) if any_})
    return {"rows_in": int(len(df)), "rows_kept": int(keep.sum()), "share_kept": float(keep.mean()),
            "stocks": len(uniq_ticks), "stocks_never_member": len(never)}
