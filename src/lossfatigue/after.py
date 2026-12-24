"""Questions that were asked once the results were known: with or against the trend, decade by decade, and what it costs
to average down.

They describe the results on all samples; no verdict uses them."""
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from . import fatigue, guard, losses, prices, study
from .books import year_move
from .config import DATA, FRONT, MAIN_DEPTH, MONTH, RESULTS, SAMPLES, SCORE_ONCE, TARGET, YEAR
from .prices import Panel
from .stats import monthly, ratio

PERIODS = (1972, 1980, 1990, 2001, 2010, 2020, 2030)


def with_trend(p: Panel, e: pd.DataFrame) -> np.ndarray:
    """+1 for a position that stood with the trend of the past year when it was opened, -1 against it, 0 unknown."""
    moved = year_move(p)[p.ends[e["month"].to_numpy()], e["market"].to_numpy()]
    return np.nan_to_num(np.sign(moved * e["side"].to_numpy()))


def by_trend(p: Panel) -> pd.DataFrame:
    """The next weeks of a lost position, and the gain of closing it, by where it stood to the trend."""
    e = losses.events(p)
    stood, rows = with_trend(p, e), []
    for name, sign in (("with the trend", 1), ("against the trend", -1)):
        mine = stood == sign
        rows.append({"position": name, "positions": int(mine.sum()),
                     **study._row(study._mean(p, e, e["after_bp"], -1, mine), "after_bp", "after_"),
                     **study._row(study._mean(p, e, -e["after_bp"] - e["cost_bp"], 1, mine), "closing_net_bp",
                                  "closing_net_")})
    return pd.DataFrame(rows)


def paths(p: Panel) -> pd.DataFrame:
    """Average gain after the loss, session by session, with and against the trend."""
    e = losses.events(p)
    stood = with_trend(p, e)
    out = losses.paths(p, e)[["sessions", "all"]]
    return out.assign(**{name: losses.paths(p, e[stood == sign])["all"]
                         for name, sign in (("with the trend", 1), ("against the trend", -1))})


def by_years(p: Panel) -> pd.DataFrame:
    """Miner's sum and the weeks after a loss, decade by decade."""
    d, e = fatigue.miner(p.without_drift(), MAIN_DEPTH), losses.events(p)
    year, stood, rows = p.days[p.ends[1:]].year.to_numpy(), with_trend(p, e), []
    for first, end in pairwise(PERIODS):
        now = (year >= first) & (year < end)
        if now.sum() < 24:
            continue
        mine = now[e["month"].to_numpy()]
        rows.append({"years": f"{year[now][0]}-{year[now][-1]}", "months": int(now.sum()),
                     **study._row(study._sum(d, rows=now), "sum", "sum_"),
                     **study._row(study._mean(p, e, e["after_bp"], -1, mine), "after_bp", "after_"),
                     **study._row(study._mean(p, e, e["after_bp"], -1, mine & (stood == -1)), "against_trend_bp",
                                  "against_trend_")})
    return pd.DataFrame(rows)


def averaging_down(p: Panel) -> pd.DataFrame:
    """A holder buys more as a position loses, up to double its size where it breaks, each time at the close after the
    loss is seen. What these purchases cost, in basis points of the first position for every one that breaks."""
    d, limit = fatigue.miner(p, MAIN_DEPTH, delay=1), MAIN_DEPTH * np.sqrt(MONTH)
    day = 1e4 * TARGET / np.sqrt(YEAR)          # a day's volatility of a position held at 10% a year
    broke = p.month_of((d.broken["opened"] + d.broken["life"]).to_numpy())
    r = ratio(day * d.adding.sum(axis=1) / (2 * limit), monthly(np.ones(len(broke)), broke, p.months))
    return pd.DataFrame([{"broken": len(broke), **study._row(r, "cost_bp")}])


def run(folder: Path = DATA) -> Path:
    for sample in SCORE_ONCE:
        guard.require_scored(sample)
    panels = {(s, "by contract"): prices.by_contract(SAMPLES[s], folder) for s in ("holdout", "research", "later")}
    panels |= {(s, "Yahoo"): prices.at_yahoo(FRONT[s], folder) for s in ("research", "later")}
    parts = {"by_trend": by_trend, "by_years": by_years, "averaging_down": averaging_down, "paths": paths}
    tables = {name: pd.concat([f(p).assign(sample=s, source=source) for (s, source), p in panels.items()])
              for name, f in parts.items()}
    return study._write({name: t[["sample", "source", *t.columns[:-2]]] for name, t in tables.items()},
                        RESULTS / "after")
