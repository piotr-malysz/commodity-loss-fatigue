"""One close a day for every market, returns across the rolls, volatility, and the month ends on which positions
open."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, dates
from .config import (
    AFTERNOON,
    AT_YAHOO,
    BY_CONTRACT,
    DATA,
    HALF_YEAR,
    HALFLIFE,
    MARKETS,
    MONTH,
    REPEATED,
    SEEN,
    UNCHANGED,
    Sample,
)


@dataclass
class Panel:
    """Sessions in rows, markets in columns."""
    days: pd.DatetimeIndex
    markets: list[str]
    r: np.ndarray               # return from one free close to the next, NaN on a day without one
    vol: np.ndarray             # volatility a session, exponentially weighted
    year_vol: np.ndarray        # and over the past year
    live: np.ndarray            # enough prices, and few of them unchanged
    locked: np.ndarray          # closes at the daily limit of the exchange
    carry: np.ndarray | None    # a year; above zero when the nearer contract is dearer
    first: int                  # first session of the sample
    ends: np.ndarray            # month ends: positions are opened at all but the last one

    @property
    def path(self) -> np.ndarray:
        """Cumulative log return; flat on days without a price."""
        return np.cumsum(np.log1p(np.nan_to_num(self.r)), axis=0)

    @property
    def age(self) -> np.ndarray:
        """Sessions since the first price of the market, below zero before it."""
        start = np.where(np.isfinite(self.r).any(axis=0), np.isfinite(self.r).argmax(axis=0), len(self.r))
        return np.arange(len(self.r))[:, None] - start

    @property
    def sector(self) -> np.ndarray:
        return np.array([MARKETS[m].sector for m in self.markets])

    @property
    def months(self) -> int:
        return len(self.ends) - 1

    def month_of(self, session) -> np.ndarray:
        """Which month of the sample a session belongs to, counted from the opening of its positions."""
        return np.searchsorted(self.ends, session, side="left") - 1

    def only(self, keep: np.ndarray) -> "Panel":
        """The markets for which ``keep`` is true."""
        k = np.flatnonzero(keep)
        return replace(self, markets=[self.markets[i] for i in k], r=self.r[:, k], vol=self.vol[:, k],
                       year_vol=self.year_vol[:, k], live=self.live[:, k], locked=self.locked[:, k],
                       carry=None if self.carry is None else self.carry[:, k])

    def without_drift(self) -> "Panel":
        """The mean return of each market over the sample taken out."""
        return replace(self, r=self.r - np.nanmean(self.r[self.first:], axis=0))

    def scrambled(self, rng: np.random.Generator) -> "Panel":
        """The same days with a random sign, one for all markets: volatility and common moves stay, memory goes."""
        return replace(self, r=self.without_drift().r * rng.choice([-1.0, 1.0], len(self.days))[:, None])


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """One row a day. Up to about 2009 a day has a single row, stamped 23:00, its settlement. Later there are hourly
    rows as well, and the row of 23:00 can hold the close of the day before: such a day takes its last afternoon
    price."""
    d = d.dropna(subset=["PRICE"])
    d = d.assign(day=d["DATETIME"].dt.normalize())
    d = d[d["day"].dt.dayofweek < 5]
    hour = d["DATETIME"].dt.hour
    out = d.groupby("day").last()
    afternoon = d[(hour >= AFTERNOON) & (hour < 23)].groupby("day").last()
    out.loc[afternoon.index] = afternoon
    return out


def across_rolls(d: pd.DataFrame) -> pd.Series:
    """Return of the contract that is held; on a roll, that of the new contract from its own price the day before."""
    price, held, before = d["PRICE"], d["PRICE_CONTRACT"], d.shift(1)
    same = held == before["PRICE_CONTRACT"]
    rolled = ~same & (held == before["FORWARD_CONTRACT"])
    base = before["PRICE"].where(same).fillna(before["FORWARD"].where(rolled))
    return (price / base - 1).where((price > 0) & (base > 0))


def limit_days(price: pd.Series, held: pd.Series) -> pd.Series:
    """Days that closed at the daily limit of the exchange: the largest move of the half years around it, repeated to
    the tick. This looks at later days, but only to recognise a rule that everyone knew at the time."""
    move = price.diff().abs().where(held == held.shift(1)).round(6).to_numpy()
    top = pd.Series(move).rolling(2 * HALF_YEAR + 1, center=True, min_periods=60).max().to_numpy()
    out = np.zeros(len(move), bool)
    for i in np.flatnonzero((move > 0) & (move >= 0.999 * top)):
        near = move[max(0, i - HALF_YEAR):i + HALF_YEAR + 1]
        out[i] = (np.abs(near - move[i]) <= 1e-4 * move[i]).sum() >= REPEATED
    return pd.Series(out, price.index)


def skip_limits(r: pd.Series, locked: pd.Series) -> pd.Series:
    """Nobody can get out at a price that is locked at the limit: its return is added to the next free close."""
    growth = (1 + r.fillna(0)).cumprod()
    free = growth[r.notna() & ~locked]
    return (free / free.shift(1).fillna(1) - 1).reindex(r.index)


def carry(d: pd.DataFrame) -> pd.Series:
    """Slope between the held contract and its neighbour, a year, averaged over a month."""
    month = {c: (d[c] // 10000) * 12 + (d[c] // 100) % 100 for c in ("CARRY_CONTRACT", "PRICE_CONTRACT")}
    gap = month["CARRY_CONTRACT"] - month["PRICE_CONTRACT"]
    slope = (-(d["CARRY"] / d["PRICE"] - 1) / gap * 12).where(gap != 0)
    return slope.rolling(MONTH, min_periods=5).mean()


def panel(r: pd.DataFrame, sample: Sample, locked: pd.DataFrame, slope: pd.DataFrame | None = None) -> Panel:
    seen = r.notna().rolling(61).sum() >= SEEN
    moving = (r == 0).rolling(61).mean() <= UNCHANGED
    vol = np.sqrt((r**2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()).ffill(limit=5)
    days = r.index
    last = pd.Series(np.arange(len(days)), days).groupby(days.to_period("M")).last().to_numpy()
    start = int(days.searchsorted(pd.Timestamp(sample.start)))
    if start - 1 not in last:
        raise ValueError("A sample starts with the first session of a month, after a run-up")
    return Panel(days=days, markets=list(r), r=r.to_numpy(), vol=vol.to_numpy(),
                 year_vol=np.sqrt((r**2).rolling(250, min_periods=120).mean()).to_numpy(),
                 live=(seen & moving).to_numpy(), locked=locked.reindex(days).eq(True).to_numpy(),
                 carry=None if slope is None else slope.reindex(days).ffill(limit=10).to_numpy(), first=start,
                 ends=last[last >= start - 1])


def by_contract(sample: Sample, folder: Path = DATA, limits: bool = True) -> Panel:
    """The main source; without ``limits`` a close at the daily limit counts as a price like any other."""
    r, locked, slope = {}, {}, {}
    for m in BY_CONTRACT:
        d = daily(data.contracts(m, sample.run_up, sample.end, folder))
        locked[m] = limit_days(d["PRICE"], d["PRICE_CONTRACT"]) if limits else pd.Series(False, d.index)
        r[m] = skip_limits(across_rolls(d), locked[m])
        slope[m] = carry(d)
    return panel(pd.DataFrame(r), sample, pd.DataFrame(locked), pd.DataFrame(slope))


def at_yahoo(sample: Sample, folder: Path = DATA) -> Panel:
    """The second source: front contracts, without the session on which the series jumps to the next contract."""
    r, locked = {}, {}
    for m in AT_YAHOO:
        close = data.front(m, sample.run_up, sample.end, folder)
        close = close[(close > 0) & (close.index.dayofweek < 5)]
        ends = pd.DatetimeIndex(dates.last_trading_days(m, close.index[0].year, close.index[-1].year + 1))
        held = pd.Series(ends.searchsorted(close.index, side="left"), close.index)
        locked[m] = limit_days(close, held)
        r[m] = skip_limits((close / close.shift(1) - 1).where(held == held.shift(1)), locked[m])
    return panel(pd.DataFrame(r), sample, pd.DataFrame(locked))
