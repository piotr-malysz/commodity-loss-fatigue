"""Dane wejściowe: panel OHLC (daty × spółki), cięcie szeregów na ciągłe segmenty, panel syntetyczny.

Segmentacja usuwa błędne odczyty (jednodniowy spadek z szybkim powrotem) i tnie szeregi w znanych zdarzeniach
korporacyjnych (spin-off), żeby zwroty i obsunięcia nie przechodziły przez sztuczne luki. Wszystkie dalsze
moduły liczą zwroty tylko w obrębie jednego segmentu (`Segmentation.pair_mask`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FIELDS = ("open", "high", "low", "close")

DEFAULT_EVENTS: dict[str, tuple[str, ...]] = {
    "EBAY": ("2015-07-20",),
    "BAX": ("2015-07-01",),
    "DHR": ("2016-07-05",),
}


@dataclass(frozen=True)
class Panel:
    """Panel cen: tablice `open/high/low/close` o kształcie (sesje, spółki); brak notowania = NaN."""
    dates: pd.DatetimeIndex
    tickers: NDArray[np.str_]
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.tickers))
        for name in FIELDS:
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name}: kształt {getattr(self, name).shape} ≠ {shape}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.close.shape

    def log_close(self) -> NDArray[np.float64]:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(self.close)

    def log_returns(self) -> NDArray[np.float64]:
        """Logarytmiczne zwroty z zamknięć; pierwszy wiersz NaN. Nie uwzględnia segmentacji."""
        lc = self.log_close()
        r = np.full_like(lc, np.nan)
        r[1:] = lc[1:] - lc[:-1]
        return r

    def masked(self, keep: NDArray[np.bool_]) -> "Panel":
        """Kopia panelu z cenami zastąpionymi przez NaN tam, gdzie `keep` jest fałszywe."""
        f = {n: np.where(keep, getattr(self, n), np.nan) for n in FIELDS}
        return Panel(self.dates, self.tickers, **f)


def _sanitize(p: Panel) -> Panel:
    """Zamienia ceny niedodatnie na NaN, a dla świec niespójnych (H poniżej O/C/L itp.) zeruje O, H, L."""
    o, h, l, c = (np.where(getattr(p, n) > 0, getattr(p, n), np.nan) for n in FIELDS)
    tol = 1e-9
    with np.errstate(invalid="ignore"):
        bad = (h < np.fmax(np.fmax(o, c), l) * (1 - tol)) | (l > np.fmin(np.fmin(o, c), h) * (1 + tol))
    o, h, l = (np.where(bad, np.nan, a) for a in (o, h, l))
    return Panel(p.dates, p.tickers, o, h, l, c)


def load_csv(path: str | Path, ticker_col: str | None = None) -> Panel:
    """Wczytuje długi CSV (date, ticker/name/symbol, open, high, low, close) do `Panel`.

    Duplikaty (data, spółka) — zostaje ostatni wiersz. Wynik przechodzi przez `_sanitize`.
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = (ticker_col or "").lower() or next((c for c in ("name", "ticker", "symbol") if c in df.columns), None)
    missing = [c for c in ("date", *FIELDS) if c not in df.columns]
    if tcol is None or tcol not in df.columns or missing:
        raise ValueError(f"CSV wymaga kolumn date, open, high, low, close i tickera; brak: {missing or [tcol]}")
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["date", tcol], keep="last")
    wide = {f: df.pivot(index="date", columns=tcol, values=f).sort_index() for f in FIELDS}
    ref = wide["close"]
    arrays = {f: wide[f].reindex(index=ref.index, columns=ref.columns).to_numpy(float) for f in FIELDS}
    return _sanitize(Panel(pd.DatetimeIndex(ref.index), ref.columns.to_numpy(str), **arrays))


def load_series(path: str | Path, dates: pd.DatetimeIndex, column: str = "close", max_gap: int = 3) -> NDArray[np.float64]:
    """Wczytuje pojedynczy szereg (np. VIX) i dopasowuje go do `dates`, dociągając braki najwyżej o `max_gap` sesji."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    s = pd.Series(df[column].to_numpy(float), index=pd.to_datetime(df["date"])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(dates)).ffill(limit=max_gap).reindex(dates).to_numpy(float)


def load_events(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Wczytuje listę zdarzeń korporacyjnych (ticker, date), w których szereg ma być przecięty."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    out: dict[str, list[str]] = {}
    for t, d in zip(df["ticker"].astype(str), df["date"].astype(str)):
        out.setdefault(t, []).append(d)
    return {k: tuple(v) for k, v in out.items()}


@dataclass(frozen=True)
class Segment:
    """Ciągły fragment szeregu jednej spółki: wiersze [start, stop) kolumny `ticker`."""
    ticker: int
    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


@dataclass
class Segmentation:
    """Wynik cięcia panelu: segmenty oraz dziennik usuniętych odczytów, cięć i kandydatów do przejrzenia."""
    segments: list[Segment]
    bad_prints: list[tuple[str, pd.Timestamp]] = field(default_factory=list)
    event_cuts: list[tuple[str, pd.Timestamp]] = field(default_factory=list)
    candidates: list[tuple[str, pd.Timestamp, float]] = field(default_factory=list)

    def ids(self, shape: tuple[int, int]) -> NDArray[np.int64]:
        """Macierz (sesje, spółki) z numerem segmentu albo −1 poza segmentami."""
        out = np.full(shape, -1, dtype=np.int64)
        for j, s in enumerate(self.segments):
            out[s.start : s.stop, s.ticker] = j
        return out

    def pair_mask(self, shape: tuple[int, int]) -> NDArray[np.bool_]:
        """Maska (sesje−1, spółki): True, gdy sesje t i t+1 leżą w tym samym segmencie (zwrot jest ważny)."""
        ids = self.ids(shape)
        return (ids[:-1] >= 0) & (ids[:-1] == ids[1:])


def segment_panel(
    panel: Panel,
    events: Mapping[str, Sequence[str]] | None = None,
    *,
    bad_drop: float = 0.15,
    bad_recovery: float = 0.8,
    event_window: int = 3,
    min_length: int = 60,
    candidate_jump: float = 0.30,
) -> Segmentation:
    """Tnie panel na ciągłe segmenty.

    Błędny odczyt: ruch o co najmniej `bad_drop`, który następnego dnia odwraca się w co najmniej `bad_recovery`,
    przy rynku poruszającym się o mniej niż połowę tego ruchu, i — gdy znane jest otwarcie — odwrócony już
    w luce nocnej. Taki dzień jest usuwany; prawdziwe krachy z odbiciem (wspólne z rynkiem lub bez odwrócenia
    na otwarciu) zostają. Zdarzenie z `events` tnie szereg w dniu największego |r| w oknie ±`event_window`
    sesji. Ruchy większe niż `candidate_jump` trafiają na listę kandydatów do przejrzenia.
    Segmenty krótsze niż `min_length` są odrzucane.
    """
    events = DEFAULT_EVENTS if events is None else events
    lc = panel.log_close()
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_ = np.log(panel.open)
    T, K = lc.shape
    thr = -np.log1p(-bad_drop)
    cand_thr = -np.log1p(-candidate_jump)
    seg = Segmentation(segments=[])
    r_all = np.full((T, K), np.nan)
    r_all[1:] = lc[1:] - lc[:-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        market = np.nanmedian(r_all, axis=1) if K >= 5 else np.zeros(T)
    market = np.nan_to_num(market)

    for k in range(K):
        name = str(panel.tickers[k])
        ok = np.isfinite(lc[:, k])
        r = r_all[:, k]
        r_next = np.append(r[1:], np.nan)
        gap_next = np.full(T, np.nan)
        gap_next[:-1] = lo_[1:, k] - lc[:-1, k]
        with np.errstate(invalid="ignore"):
            bad = (np.abs(r) >= thr) & (np.sign(r_next) == -np.sign(r)) & (np.abs(r_next) >= bad_recovery * np.abs(r))
            bad &= np.abs(market) < 0.5 * np.abs(r)
            overnight = np.sign(gap_next) == -np.sign(r)
            overnight &= np.abs(gap_next) >= bad_recovery * np.abs(r)
            bad &= np.where(np.isfinite(gap_next), overnight, True)
        for t in np.flatnonzero(bad):
            seg.bad_prints.append((name, panel.dates[t]))
        ok &= ~bad

        cut = np.zeros(T, dtype=bool)
        for d in events.get(name, ()):
            pos = int(panel.dates.searchsorted(pd.Timestamp(d)))
            lo, hi = max(1, pos - event_window), min(T, pos + event_window + 1)
            window = r[lo:hi]
            if lo < hi and np.isfinite(window).any():
                t = lo + int(np.nanargmax(np.abs(window)))
                cut[t] = True
                seg.event_cuts.append((name, panel.dates[t]))

        with np.errstate(invalid="ignore"):
            big = (np.abs(r) >= cand_thr) & ~bad & ~cut & ~np.roll(bad, 1)
        for t in np.flatnonzero(big):
            seg.candidates.append((name, panel.dates[t], float(np.expm1(r[t]))))

        prev_ok = np.concatenate(([False], ok[:-1]))
        starts = np.flatnonzero(ok & (~prev_ok | cut))
        bounds = np.append(starts, T)
        for a, b in zip(bounds[:-1], bounds[1:]):
            stop = a + int(np.argmin(np.append(ok[a:b], False)))
            if stop - a >= min_length:
                seg.segments.append(Segment(k, int(a), int(stop)))
    return seg


@dataclass(frozen=True)
class SegmentStack:
    """Log-ceny segmentów jako kolumny wyrównane do początku (wiersz 0 = start segmentu), dopełnione NaN."""
    logp: NDArray[np.float64]
    ticker: NDArray[np.int64]
    length: NDArray[np.int64]
    start: NDArray[np.int64] | None = None

    @property
    def returns(self) -> NDArray[np.float64]:
        return np.diff(self.logp, axis=0)

    def daily_drift(self) -> float:
        return float(np.nanmean(self.returns))


def stack_segments(panel: Panel, segmentation: Segmentation) -> SegmentStack:
    """Układa segmenty panelu w `SegmentStack` — wejście analizy epizodów obsunięć."""
    segs = segmentation.segments
    if not segs:
        raise ValueError("Brak segmentów — za krótkie szeregi albo zbyt agresywne cięcie.")
    lc = panel.log_close()
    lengths = np.array([s.length for s in segs])
    out = np.full((lengths.max(), len(segs)), np.nan)
    for j, s in enumerate(segs):
        out[: s.length, j] = lc[s.start : s.stop, s.ticker]
    return SegmentStack(out, np.array([s.ticker for s in segs]), lengths, np.array([s.start for s in segs]))


def _garch(rng: np.random.Generator, target_var: NDArray, T: int, a: float = 0.07, b: float = 0.91):
    omega = target_var * (1.0 - a - b)
    z = rng.standard_normal((T,) + target_var.shape)
    var = np.empty_like(z)
    eps = np.empty_like(z)
    v = target_var.astype(float).copy()
    for t in range(T):
        var[t] = v
        eps[t] = np.sqrt(v) * z[t]
        v = omega + a * eps[t] ** 2 + b * v
    return var, eps


def synthetic_panel(
    n_tickers: int = 60,
    n_days: int = 1259,
    *,
    seed: int = 0,
    mu_annual: float = 0.10,
    market_vol: float = 0.14,
    idio_vol_median: float = 0.22,
    spread_median: float = 0.002,
    jump_rate: float = 1.5,
    intraday_steps: int = 48,
    overnight_share: float = 0.25,
    spread_dispersion: float = 0.5,
    start: str = "2013-02-08",
    return_spread: bool = False,
) -> Panel | tuple[Panel, NDArray[np.float64]]:
    """Panel syntetyczny: czynnik rynkowy i idiosynkratyczny z GARCH-em, skoki, ścieżki śróddzienne i znany spread kwotowań (do testów i `demo`)."""
    rng = np.random.default_rng(seed)
    T, K, n, s = n_days, n_tickers, intraday_steps, overnight_share
    mu = mu_annual / 252

    vm, em = _garch(rng, np.array(market_vol**2 / 252), T)
    beta = rng.uniform(0.6, 1.4, K)
    vi, ei = _garch(rng, (idio_vol_median * np.exp(0.35 * rng.standard_normal(K))) ** 2 / 252, T)
    var = beta**2 * vm[:, None] + vi
    eps = beta * em[:, None] + ei
    o = s * eps + np.sqrt(s * (1 - s) * var) * rng.standard_normal((T, K))
    u = eps - o + mu
    jumps = (rng.random((T, K)) < jump_rate / 252) * rng.normal(-0.02, 0.05, (T, K))
    o = o + jumps

    spread0 = spread_median * np.exp(spread_dispersion * rng.standard_normal(K))
    S = spread0 * np.sqrt(var / var.mean(axis=0))

    e_close = np.log(50.0) + 0.5 * rng.standard_normal(K)
    out = {f: np.empty((T, K)) for f in FIELDS}
    steps = np.arange(n + 1) / n
    for t in range(T):
        e_open = e_close + o[t]
        b = np.cumsum(rng.standard_normal((K, n)) * np.sqrt((1 - s) * var[t] / n)[:, None], axis=1)
        b = np.concatenate([np.zeros((K, 1)), b], axis=1)
        path = e_open[:, None] + b - steps * (b[:, -1] - u[t])[:, None]
        trades = path + rng.choice((-0.5, 0.5), size=path.shape) * S[t][:, None]
        out["open"][t], out["close"][t] = trades[:, 0], trades[:, -1]
        out["high"][t], out["low"][t] = trades.max(axis=1), trades.min(axis=1)
        e_close = path[:, -1]

    dates = pd.bdate_range(start, periods=T)
    tickers = np.array([f"S{k:03d}" for k in range(K)])
    panel = Panel(dates, tickers, **{f: np.exp(v) for f, v in out.items()})
    return (panel, S) if return_spread else panel


def inject_artifacts(panel: Panel, seed: int = 1) -> tuple[Panel, dict[str, tuple[str, ...]]]:
    """Wstawia jeden błędny odczyt (−30% na jeden dzień) i jedno zdarzenie (trwały spadek o 40%); zwraca panel i zdarzenie."""
    rng = np.random.default_rng(seed)
    T, K = panel.shape
    f = {n: getattr(panel, n).copy() for n in FIELDS}
    k_bad, k_spin = rng.choice(K, 2, replace=False)
    t_bad, t_spin = T // 4, T // 2
    for n in FIELDS:
        f[n][t_bad, k_bad] *= 0.7
        f[n][t_spin:, k_spin] *= 0.6
    events = {str(panel.tickers[k_spin]): (str(panel.dates[t_spin].date()),)}
    return Panel(panel.dates, panel.tickers, **f), events
