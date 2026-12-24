import urllib.request
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lossfatigue import data, prices
from lossfatigue.config import BY_CONTRACT, Sample


def restless(sessions: int, markets: int, rng: np.random.Generator, memory: float = 0.0) -> np.ndarray:
    """Daily returns with volatility that comes in clusters. With ``memory`` a slow common drift of each market carries
    a part of the variance, so that losses go on; below zero a part of every move is taken back on the next day."""
    log_vol, drift, out = np.zeros(markets), np.zeros(markets), np.empty((sessions, markets))
    for t in range(sessions):
        log_vol = 0.98 * log_vol + 0.08 * rng.standard_normal(markets)
        drift = 0.98 * drift + 0.2 * rng.standard_normal(markets)
        shock = rng.standard_normal(markets)
        out[t] = 0.012 * np.exp(log_vol) * (shock + max(memory, 0) * drift)
    if memory < 0:
        out = out + memory * np.vstack([np.zeros(markets), out[:-1]])
    return out


def market_panel(r: np.ndarray, first: str = "2002-01-01", start: str = "2000-01-03", carry=None,
                 locked=None) -> prices.Panel:
    days = pd.bdate_range(start, periods=len(r))
    names = BY_CONTRACT[:r.shape[1]]
    sample = Sample(first, days[-1].date().isoformat(), start)
    closed = pd.DataFrame(np.zeros(r.shape, bool) if locked is None else locked, days, names)
    slope = None if carry is None else pd.DataFrame(carry, days, names)
    p = prices.panel(pd.DataFrame(r, days, names), sample, closed, slope)
    return replace(p, r=p.r.copy())         # so that a test may write its own days into it


@pytest.fixture(scope="session")
def walk():
    """Twelve markets without memory, twenty years."""
    rng = np.random.default_rng(5)
    r = restless(5200, 12, rng)
    return market_panel(r, carry=np.cumsum(0.002 * rng.standard_normal(r.shape), axis=0))


@pytest.fixture(scope="session")
def tired():
    """The same markets with losses that go on."""
    return market_panel(restless(5200, 12, np.random.default_rng(5), memory=0.09))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test asked for a download")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(data, "yahoo_file", refuse)
