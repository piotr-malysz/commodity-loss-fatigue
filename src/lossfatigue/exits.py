"""Stop losses on commodity books, and the price at which the exit is booked.

The setting is that of Fan and Zhang (2024): books of halves with equal weights, renewed every month, a stop on every
position that is checked at the close, and cash from the exit to the end of the month."""
from itertools import pairwise

import numpy as np
import pandas as pd

from .books import halves, year_move
from .config import COST_BP, MIN_MARKETS, RANDOM_BOOKS, SEED, STOPS
from .fatigue import SIDES
from .losses import next_free
from .prices import Panel
from .stats import ratio

EXITS = ("at the stop", "same close", "next close")


def positions(p: Panel, trailing: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Gain of every possible position over its month: without a stop (months x markets x sides), and with each stop and
    each exit (two more axes)."""
    growth, free = np.exp(p.path), next_free(p.r)
    shape = (p.months, len(p.markets), len(SIDES))
    plain, stopped = np.zeros(shape), np.zeros((*shape, len(STOPS), len(EXITS)))
    for month, (a, b) in enumerate(pairwise(p.ends)):
        for k, side in enumerate(SIDES):
            value = 1 + side * (growth[a:b + 1] / growth[a] - 1)
            best = np.maximum.accumulate(value, axis=0) if trailing else np.ones_like(value)
            plain[month, :, k] = value[-1] - 1
            for s, stop in enumerate(STOPS):
                hit = value[1:] <= best[1:] * (1 - stop)
                stopped[month, :, k, s] = (value[-1] - 1)[:, None]
                for j in np.flatnonzero(hit.any(axis=0)):
                    h = hit[:, j].argmax() + 1
                    out = min(free[a + h, j] - a, b - a)
                    stopped[month, j, k, s] = best[h - 1, j] * (1 - stop) - 1, value[h, j] - 1, value[out, j] - 1
    return plain, stopped


def held(p: Panel) -> dict[str, np.ndarray]:
    """Sides of the momentum and the carry book in every month, zero where a market is left out."""
    moved, out = year_move(p), {}
    for name, signal in (("momentum", moved), ("carry", p.carry)):
        rows = []
        for a in p.ends[:-1]:
            ok = p.live[a] & np.isfinite(moved[a]) & np.isfinite(signal[a])
            rows.append(halves(signal[a], ok) if ok.sum() >= MIN_MARKETS else np.zeros(len(ok)))
        out[name] = np.array(rows)
    return out


def _weights(side: np.ndarray) -> np.ndarray:
    """Half the book long, half short, equal weights within each: months x markets x sides."""
    legs = np.stack([side > 0, side < 0], axis=2).astype(float)
    return 0.5 * legs / np.maximum(legs.sum(axis=1, keepdims=True), 1)


def _book(weights: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return (weights.reshape(*weights.shape, *(1,) * (gains.ndim - 3)) * gains).sum(axis=(1, 2))


def table(p: Panel, trailing: bool = True) -> pd.DataFrame:
    """What a stop adds, in percentage points a year, by the price of the exit; the same for books drawn by lot."""
    plain, stopped = positions(p, trailing)
    trade = 1e-4 * np.array([COST_BP[s] for s in p.sector])
    changed = (stopped[..., 0] != plain[..., None]).astype(float)       # positions that were stopped
    rows = []
    for name, side in held(p).items():
        on = side.any(axis=1)
        w = _weights(side)[on]
        base, with_stop = _book(w, plain[on]), _book(w, stopped[on])
        cost = _book(w, changed[on] * 2 * trade[None, :, None, None])
        for s, stop in enumerate(STOPS):
            for x, exit_ in enumerate(EXITS):
                new = with_stop[:, s, x]
                net = ratio(1200 * (new - base - cost[:, s]), np.ones(on.sum()))
                rows.append({"book": name, "stop": stop, "exit": exit_, "mean_pct": 1200 * base.mean(),
                             "gain_pp": 1200 * (new - base).mean(), "sharpe_before": _sharpe(base),
                             "sharpe_after": _sharpe(new), "net_gain_pp": net["estimate"], "lo90": net["lo90"],
                             "hi90": net["hi90"], "stopped_pct": 100 * float((changed[on][..., s] * (w > 0)).sum()
                                                                            / (w > 0).sum())})
    rng = np.random.default_rng(SEED)
    live = held(p)["momentum"] != 0
    on, gains = live.any(axis=1), np.empty((RANDOM_BOOKS, len(STOPS), len(EXITS)))
    for k in range(RANDOM_BOOKS):
        lot = np.where(live, rng.random(live.shape), np.nan)
        side = np.where(live, np.where(lot > np.nanmedian(np.where(on[:, None], lot, 0.0), axis=1)[:, None], 1, -1), 0)
        w = _weights(side)[on]
        gains[k] = 1200 * (_book(w, stopped[on]) - _book(w, plain[on])[:, None, None]).mean(axis=0)
    rows += [{"book": "drawn by lot", "stop": stop, "exit": exit_, "gain_pp": gains[:, s, x].mean(),
              "sd_over_draws": gains[:, s, x].std()} for s, stop in enumerate(STOPS) for x, exit_ in enumerate(EXITS)]
    return pd.DataFrame(rows)


def _sharpe(monthly: np.ndarray) -> float:
    return float(np.sqrt(12) * monthly.mean() / monthly.std())
