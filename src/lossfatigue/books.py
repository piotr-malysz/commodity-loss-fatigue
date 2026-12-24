"""Books of commodity futures under a loss limit: how much volatility may a book carry?"""
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import (
    ALLOWED_SUM,
    ALLOWED_SUMS,
    BOOK_LIMIT,
    BOOK_VOLS,
    HALFLIFE,
    MIN_MARKETS,
    PATH_BLOCK,
    PATHS,
    PLANNED,
    SEED,
    SHARPE,
    TARGET,
    YEAR,
)
from .prices import Panel
from .theory import drawdown_depth, effective_depth, endurance_limit, failure_chance

BOOKS = ("trend", "momentum", "carry", "long only")


def halves(signal: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """+1 for the upper half of the markets, -1 for the lower one."""
    middle = np.median(signal[ok])
    return np.where(ok, np.where(signal > middle, 1.0, -1.0), 0.0)


def year_move(p: Panel) -> np.ndarray:
    """Log return of the past year, for markets that have been there for one."""
    path = p.path
    out = np.full(path.shape, np.nan)
    out[YEAR:] = path[YEAR:] - path[:-YEAR]
    return np.where(p.age >= YEAR, out, np.nan)


def sides(p: Panel, a: int, moved: np.ndarray) -> dict[str, np.ndarray]:
    """What each book holds after the month end ``a``."""
    ok = p.live[a] & np.isfinite(p.vol[a]) & np.isfinite(moved[a])
    paid = ok & np.isfinite(p.carry[a]) if p.carry is not None else np.zeros_like(ok)
    out = {"trend": np.where(ok, np.sign(moved[a]), 0.0), "long only": ok.astype(float)}
    if ok.sum() >= MIN_MARKETS:
        out["momentum"] = halves(moved[a], ok)
    if paid.sum() >= MIN_MARKETS:
        out["carry"] = halves(p.carry[a], paid)
    return out if ok.sum() >= MIN_MARKETS else {}


def daily(p: Panel) -> pd.DataFrame:
    """Returns session by session: positions renewed at month ends in proportion to 1 / volatility, each book scaled to
    10% volatility a year by its own past, up to the day before."""
    r, moved = np.nan_to_num(p.r), year_move(p)
    raw = np.full((len(p.days), len(BOOKS)), np.nan)
    last = pd.Series(np.arange(len(p.days)), p.days).groupby(p.days.to_period("M")).last().to_numpy()
    for a, b in pairwise(last):
        for name, side in sides(p, a, moved).items():
            held = side != 0
            raw[a + 1:b + 1, BOOKS.index(name)] = r[a + 1:b + 1, held] @ (side[held] / p.vol[a, held]) / held.sum()
    raw = pd.DataFrame(raw, p.days, BOOKS)
    vol = np.sqrt((raw**2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean() * YEAR).shift(1)
    return (TARGET * raw / vol).iloc[p.first:]


def years(book: np.ndarray, vol: float, sharpe: float = SHARPE, block: int = PATH_BLOCK, count: int = PATHS,
          seed: int = SEED, sessions: int = YEAR) -> np.ndarray:
    """Simulated years of a book: stretches of its own history, put together and set to a volatility and a Sharpe ratio.
    With blocks of a quarter the memory of the returns stays, with blocks of a day it goes."""
    z = (book - book.mean()) / (book.std() * np.sqrt(YEAR))
    starts = np.random.default_rng(seed).integers(0, len(z), (count, sessions // block + 1))
    picks = (starts[:, :, None] + np.arange(block)) % len(z)
    return z[picks.reshape(count, -1)[:, :sessions]] * vol + sharpe * vol / YEAR


def reached(path: np.ndarray, limit: float) -> float:
    """Share of the years in which the book falls by ``limit`` from its highest value."""
    value = np.cumprod(1 + path, axis=1)
    best = np.maximum(np.maximum.accumulate(value, axis=1), 1.0)
    return float((value <= (1 - limit) * best).any(axis=1).mean())


def planned(vol: float, limit: float, sharpe: float = SHARPE, allowed: float = 1.0) -> float:
    """Chance to reach the limit within a year by the formula for a random walk, for a book that breaks at Miner's sum
    ``allowed``: it takes damage as if its variance were 1 / allowed times larger."""
    s = vol / np.sqrt(YEAR)
    return float(failure_chance(YEAR, s / np.sqrt(allowed), effective_depth(drawdown_depth(limit), s),
                                (sharpe * vol - vol**2 / 2) / YEAR))


def size(limit: float, sharpe: float = SHARPE, allowed: float = 1.0, chance: float = PLANNED) -> float:
    """The volatility a year at which that chance is ``chance``."""
    return brentq(lambda v: planned(v, limit, sharpe, allowed) - chance, 0.002, 1.0, xtol=1e-6)


def endurance(limit: float, sharpe: float = SHARPE) -> float:
    """Volatility a year below which the drift of the book heals faster than its volatility damages."""
    depth = float(drawdown_depth(limit))
    vol = 2 * depth * sharpe / (1 + depth)
    assert np.isclose(endurance_limit((sharpe * vol - vol**2 / 2) / YEAR, depth) * np.sqrt(YEAR), vol)
    return vol


def design(returns: pd.DataFrame, limit: float = BOOK_LIMIT) -> pd.DataFrame:
    """Books sized for a chance of 5% a year with different allowed damage sums, and how often they then reach the limit
    in years with memory and in years without."""
    rows = []
    for allowed in ALLOWED_SUMS:
        vol = size(limit, allowed=allowed)
        for name in returns:
            b = returns[name].dropna().to_numpy()
            rows.append({"allowed_sum": allowed, "vol_pct": 100 * vol, "book": name, "planned_pct": 100 * PLANNED,
                         "real_pct": 100 * reached(years(b, vol), limit),
                         "no_memory_pct": 100 * reached(years(b, vol, block=1), limit)})
    return pd.DataFrame(rows)


def design_draws(returns: pd.DataFrame, limit: float = BOOK_LIMIT, draws: int = 300, count: int = 3000) -> np.ndarray:
    """Average real chance of the four books, in per cent, by the plain formula and with the allowed sum, in histories
    that are resampled by the year."""
    vols = [size(limit, allowed=allowed) for allowed in (1.0, ALLOWED_SUM)]
    history = [returns[name].dropna().to_numpy() for name in returns]
    rng, out = np.random.default_rng(SEED), np.zeros((draws, 2))
    for k in range(draws):
        for b in history:
            starts = rng.integers(0, len(b), len(b) // YEAR + 1)
            again = b[((starts[:, None] + np.arange(YEAR)) % len(b)).ravel()[:len(b)]]
            unit = years(again, 1.0, sharpe=0.0, count=count, seed=k)
            out[k] += [100 * reached(unit * v + SHARPE * v / YEAR, limit) / len(history) for v in vols]
    return out


def lives(returns: pd.DataFrame, limit: float = BOOK_LIMIT, longest: int = 40, count: int = 2000) -> pd.DataFrame:
    """Wöhler's curve of a book: years until half of the simulated histories have reached the limit, by volatility,
    next to the formula for a random walk. Empty where fewer than half do within ``longest`` years."""
    depth, rows, sessions = float(drawdown_depth(limit)), [], longest * YEAR
    grid = np.arange(5, sessions + 1, 5)
    units = {name: years(returns[name].dropna().to_numpy(), 1.0, sharpe=0.0, count=count, sessions=sessions)
             for name in returns}
    for vol in BOOK_VOLS:
        s = vol / np.sqrt(YEAR)
        walk = failure_chance(grid, s, effective_depth(depth, s), (SHARPE * vol - vol**2 / 2) / YEAR) >= 0.5
        row = {"vol_pct": 100 * vol, "random walk": grid[walk.argmax()] / YEAR if walk.any() else np.nan}
        for name, unit in units.items():
            value = np.cumsum(np.log1p(vol * (unit + SHARPE / YEAR)), axis=1)
            fell = np.maximum(np.maximum.accumulate(value, axis=1), 0) - value >= depth
            half = np.median(np.where(fell.any(axis=1), fell.argmax(axis=1) + 1, np.inf))
            row[name] = half / YEAR if np.isfinite(half) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def policies(book: np.ndarray, limit: float = BOOK_LIMIT, count: int = 2 * PATHS) -> pd.DataFrame:
    """Two schools of design under the same limit and the same chance to reach it, 5% a year. Safe life: a constant
    volatility, never touched. Damage tolerant: a larger one that is cut when an inspection finds a loss."""
    unit = years(book, 1.0, sharpe=0.0, count=count)
    rules = {
        "safe life: constant volatility": lambda fall: np.ones_like(fall),
        "damage tolerant: half the volatility below half the limit": lambda fall: np.where(fall >= limit / 2, 0.5, 1.0),
        "damage tolerant: volatility in proportion to the room left": lambda fall: np.maximum(1 - fall / limit, 0),
    }

    def run(rule, vol):
        value, best, broken = np.ones(len(unit)), np.ones(len(unit)), np.zeros(len(unit), bool)
        for t in range(YEAR):
            step = vol * rule(1 - value / best) * (unit[:, t] + SHARPE / YEAR)
            value = np.where(broken, value, value * (1 + step))
            best = np.maximum(best, value)
            broken |= value <= (1 - limit) * best
        return broken.mean(), 100 * (value - 1)

    rows = []
    for name, rule in rules.items():
        low, high = 0.01, 1.0
        for _ in range(16):
            middle = (low + high) / 2
            low, high = (middle, high) if run(rule, middle)[0] < PLANNED else (low, middle)
        chance, result = run(rule, low)
        rows.append({"policy": name, "vol_pct": 100 * low, "chance_pct": 100 * chance, "mean_pct": result.mean(),
                     "median_pct": np.median(result), "worst_tenth_pct": np.quantile(result, 0.1)})
    return pd.DataFrame(rows)


def character(returns: pd.DataFrame) -> pd.DataFrame:
    """Each book as it ran: volatility, Sharpe ratio, tails, worst fall."""
    rows = []
    for name in returns:
        b = returns[name].dropna()
        value = (1 + b).cumprod()
        rows.append({"book": name, "from": b.index[0].date(), "to": b.index[-1].date(),
                     "vol_pct": 100 * b.std() * np.sqrt(YEAR), "sharpe": b.mean() / b.std() * np.sqrt(YEAR),
                     "skew": b.skew(), "kurtosis": b.kurt(),
                     "worst_fall_pct": 100 * float((1 - value / value.cummax().clip(lower=1)).max())})
    return pd.DataFrame(rows)

