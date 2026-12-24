"""A position that has lost a month's volatility: what the next weeks bring, and what it is worth to close it."""
from itertools import pairwise

import numpy as np
import pandas as pd

from .config import COST_BP, LOSS, MONTH, PAUSE, QUICK, SEED, TARGET, YEAR
from .fatigue import SIDES
from .prices import Panel
from .stats import resamples, summary

UNIT = 1e4 * TARGET / np.sqrt(12)       # basis points of a position held at 10% volatility a year


def next_free(r: np.ndarray) -> np.ndarray:
    """The first session after each one on which the market can be traded: with a price that is not locked at the limit.
    Beyond the last session if there is none."""
    out, later = np.full(r.shape, len(r)), np.full(r.shape[1], len(r))
    for t in range(len(r) - 1, -1, -1):
        out[t] = later
        later = np.where(np.isfinite(r[t]), t, later)
    return out


def events(p: Panel, loss: float = LOSS, pause: int = PAUSE) -> pd.DataFrame:
    """Positions opened at a month end that lost ``loss`` monthly volatilities before the next one. They are closed at
    the next close after the loss is seen, and bought back ``pause`` sessions later."""
    growth, free, last = np.exp(p.path), next_free(p.r), len(p.days) - 1
    trade = 1e-4 * np.array([COST_BP[s] for s in p.sector])
    rows = []
    for month, (a, b) in enumerate(pairwise(p.ends)):
        gain = growth[a:b + 1] / growth[a] - 1
        vol = p.vol[a] * np.sqrt(MONTH)
        for side in SIDES:
            lost = side * gain[1:] <= -loss * vol
            for j in np.flatnonzero(lost.any(axis=0) & p.live[a]):
                seen = a + 1 + lost[:, j].argmax()
                out = free[seen, j]
                if out + pause <= last:
                    unit = UNIT / vol[j]
                    rows.append((month, j, side, seen - a, seen, out, unit / growth[a, j],
                                 side * unit * (growth[out + pause, j] - growth[out, j]) / growth[a, j],
                                 2 * unit * trade[j]))
    return pd.DataFrame(rows, columns=["month", "market", "side", "sessions", "seen", "out", "unit", "after_bp",
                                       "cost_bp"])


def paths(p: Panel, e: pd.DataFrame, longest: int = 63) -> pd.DataFrame:
    """Average gain of the lost positions, session by session after the close at which they could have been closed."""
    growth = np.exp(p.path)
    e = e[e["out"] + longest < len(growth)]
    steps = np.arange(longest + 1)
    move = growth[e["out"].to_numpy()[:, None] + steps, e["market"].to_numpy()[:, None]]
    gain = (e["side"] * e["unit"]).to_numpy()[:, None] * (move - move[:, :1])
    quick = quickly(e)
    return pd.DataFrame({"sessions": steps, "all": gain.mean(axis=0), "quick": gain[quick].mean(axis=0),
                         "slow": gain[~quick].mean(axis=0)})


def quickly(e: pd.DataFrame) -> np.ndarray:
    """Whether the loss was made in at most ``QUICK`` sessions."""
    return (e["sessions"] <= QUICK).to_numpy()


def beyond_trend(p: Panel, e: pd.DataFrame, pause: int = PAUSE) -> dict[str, float]:
    """What a loss says next to the trends of 1, 3 and 12 months: its slope when the next weeks of every market, on
    every day of the sample, are regressed on all four."""
    path, growth, free, days = p.path, np.exp(p.path), next_free(p.r), len(p.days)
    trends = np.full((3, *path.shape), np.nan)
    for k, h in enumerate((MONTH, 3 * MONTH, YEAR)):
        trends[k, h:] = (path[h:] - path[:-h]) / (p.vol[h:] * np.sqrt(h))
    trends[:, p.age < YEAR] = np.nan
    t, j = np.nonzero(p.live & np.isfinite(trends).all(axis=0) & (free + pause < days))
    inside = t >= p.ends[0]
    t, j = t[inside], j[inside]

    def later(t, j):
        out = free[t, j]
        return UNIT / (p.vol[t, j] * np.sqrt(MONTH)) * (growth[out + pause, j] - growth[out, j]) / growth[t, j]

    def moments(x, y, month):
        full, side = np.zeros((p.months, 4, 4)), np.zeros((p.months, 4))
        np.add.at(full, month, x[:, :, None] * x[:, None, :])
        np.add.at(side, month, x * y[:, None])
        return full, side

    month = np.clip(p.month_of(t), 0, p.months - 1)
    ordinary = moments(np.column_stack([trends[:, t, j].T, np.zeros(len(t))]), later(t, j), month)
    s, k, i = (e[c].to_numpy() for c in ("side", "seen", "market"))
    known = np.isfinite(trends[:, k, i]).all(axis=0)
    s, k, i = s[known], k[known], i[known]
    # long and short are mirror images on an ordinary day; the loss belongs to one of them
    x = np.column_stack([s[:, None] * trends[:, k, i].T, np.ones(len(s))])
    lost, plain = moments(x, s * later(k, i), e["month"].to_numpy()[known]), 2 * ordinary[0]
    lost[0][:, :3, :3] = 0.0
    lost[1][:, :3] = 0.0
    a, b = plain + lost[0], 2 * ordinary[1] + lost[1]
    picks = resamples(p.months, seed=SEED)
    draws = np.linalg.solve(a[picks].sum(axis=1), b[picks].sum(axis=1)[..., None])[:, 3, 0]
    return summary(np.linalg.solve(a.sum(axis=0), b.sum(axis=0))[3], draws, sign=-1)
