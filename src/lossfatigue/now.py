"""Stress and expected life of positions in every market today, and the volatility that a loss limit allows a book."""
import numpy as np
import pandas as pd

from . import books, fatigue, prices
from .config import ALLOWED_SUM, DATA, MARKETS, PLANNED, SHARPE, YEAR, Sample
from .study import frozen
from .theory import drawdown_depth


def table(p: prices.Panel, limit: float, curve: fatigue.Curve) -> pd.DataFrame:
    """One row a market, the most stressed first."""
    sigma = fatigue.steady_vol(p)[-1]
    stress = sigma / drawdown_depth(limit)
    out = pd.DataFrame({
        "market": [MARKETS[m].name for m in p.markets],
        "volatility, % a year": 100 * sigma * np.sqrt(YEAR),
        "stress": stress,
        "median life, sessions": curve.life(stress),
        "broken in a month, %": 100 * curve.chance(21, stress),
        "in a quarter, %": 100 * curve.chance(63, stress),
    })
    return out[p.live[-1]].sort_values("stress", ascending=False)


def report(folder=DATA, limit: float = 0.10) -> str:
    today = pd.Timestamp.today().normalize()
    month, past = today.replace(day=1), today - pd.DateOffset(years=2)
    p = prices.at_yahoo(Sample(*(d.date().isoformat() for d in (month, today, past))), folder)
    rows = table(p, limit, frozen()["curve"])
    numbers = rows.to_string(index=False, float_format=lambda x: f"{x:.2f}" if x < 1 else f"{x:.0f}")
    plain, allowed = (100 * books.size(limit, allowed=s) for s in (1.0, ALLOWED_SUM))
    return (f"Closes of {p.days[-1].date()}. A position breaks once it has lost {limit:.0%} from its best value.\n\n"
            f"{numbers}\n\n"
            f"A book with a Sharpe ratio of {SHARPE} and the same limit may carry {allowed:.1f}% volatility a year if\n"
            f"it is to reach the limit in {PLANNED:.0%} of the years ({plain:.1f}% by the formula for a random walk).\n"
            f"Its endurance limit is {100 * books.endurance(limit):.1f}%.")
