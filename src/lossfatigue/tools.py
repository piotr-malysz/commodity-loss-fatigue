"""Do the other tools of the bridge engineer say more about the next failure than volatility does?

A specimen is a market at a month end, long or short. A logistic regression gives the chance that it breaks within the
next weeks from three volatilities; each tool is added to them, one at a time."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import structures
from .config import HALFLIFE, MONTH, TASKS, YEAR
from .fatigue import SIDES, cycles, repaired_damage
from .prices import Panel
from .theory import drawdown_depth

VOLATILITY = ["vol10", "vol60", "vol250"]
TOOLS = {
    "rainflow, Eurocode range": ["range3", "range5"],
    "rainflow, big cycles": ["big"],
    "Miner's damage with repair": ["damage", "age"],
    "beam curvature": ["beam"],
    "cable tension": ["cable"],
    "Euler load": ["euler"],
    "natural frequency": ["frequency", "crossings"],
}
TREND = {"trend, for comparison": ["month", "year"]}
REPAIR = 0.10                   # a loss of 10% resets Miner's damage
FOLDS, EMBARGO = 5, 12          # of the research sample; months left out on both sides of a fold


def specimens(p: Panel) -> pd.DataFrame:
    """What the tools say at every month end, for markets with a year of prices, and whether the position broke within
    the time of each task."""
    path, longest, ready = p.path, max(h for _, h in TASKS.values()), p.live & (p.age >= YEAR)
    fast = np.sqrt((pd.DataFrame(p.r) ** 2).ewm(halflife=10, min_periods=HALFLIFE).mean()).ffill(limit=5).to_numpy()
    common = {"vol10": np.log(fast), "vol60": np.log(p.vol), "vol250": np.log(p.year_vol), **cycles(p)}
    common["frequency"], common["crossings"] = structures.natural_frequency(path)
    ends = p.ends[:-1][p.ends[:-1] + longest < len(path)]
    parts = []
    for side in SIDES:
        own = side * path
        since_high, fall, since_low, rise = structures.excursions(own)
        damage, age = repaired_damage(own, REPAIR)
        table = common | {
            "beam": structures.beam_curvature(own, p.vol), "cable": structures.cable_tension(p.vol, since_high, fall),
            "euler": structures.euler_load(p.vol, since_low, rise), "damage": np.log(np.maximum(damage, 1e-6)),
            "age": np.log1p(age), "month": _moved(own, p.vol, MONTH), "year": _moved(own, p.vol, YEAR)}
        for month, a in enumerate(ends):
            row = pd.DataFrame({name: x[a] for name, x in table.items()})
            loss = np.maximum.accumulate(own[a:a + longest + 1], axis=0) - own[a:a + longest + 1]
            for task, (limit, sessions) in TASKS.items():
                row[task] = (loss[:sessions + 1] >= drawdown_depth(limit)).any(axis=0)
            row.insert(0, "side", side)
            row.insert(0, "market", range(len(row)))
            row.insert(0, "month_no", month)
            parts.append(row[ready[a]])
    return pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def _moved(path: np.ndarray, vol: np.ndarray, sessions: int) -> np.ndarray:
    """Return over the past sessions in units of its volatility."""
    out = np.full(path.shape, np.nan)
    out[sessions:] = (path[sessions:] - path[:-sessions]) / (vol[sessions:] * np.sqrt(sessions))
    return out


@dataclass(frozen=True)
class Logit:
    """Logistic regression on standardized columns; values beyond the first and last per cent count as those."""
    columns: list[str]
    low: np.ndarray
    high: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    slopes: np.ndarray          # the constant first

    def _design(self, f: pd.DataFrame) -> np.ndarray:
        x = np.clip(f[self.columns].to_numpy(dtype=float), self.low, self.high)
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.sd])

    def chance(self, f: pd.DataFrame) -> np.ndarray:
        return np.clip(1 / (1 + np.exp(-self._design(f) @ self.slopes)), 1e-6, 1 - 1e-6)


def logit(f: pd.DataFrame, columns: list[str], broke: np.ndarray, ridge: float = 1.0) -> Logit:
    """Fitted by Newton's method, with a slight pull of the slopes towards zero."""
    x = f[columns].to_numpy(dtype=float)
    low, high = np.quantile(x, [0.01, 0.99], axis=0)
    x = np.clip(x, low, high)
    model = Logit(columns, low, high, x.mean(axis=0), np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0), np.zeros(1))
    z, y = model._design(f), broke.astype(float)
    b = np.zeros(z.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    penalty = ridge * np.diag(np.r_[0.0, np.ones(len(columns))])
    for _ in range(50):
        q = 1 / (1 + np.exp(-z @ b))
        step = np.linalg.solve((z * (q * (1 - q))[:, None]).T @ z + penalty, z.T @ (q - y) + penalty @ b)
        b -= step
        if np.abs(step).max() < 1e-9:
            break
    return Logit(columns, low, high, model.mean, model.sd, b)


def log_loss(chance: np.ndarray, broke: np.ndarray) -> np.ndarray:
    return -np.where(broke, np.log(chance), np.log(1 - chance))


def models(f: pd.DataFrame) -> pd.DataFrame:
    """Volatility alone and with each tool, fitted on the whole table: the numbers another sample is scored with."""
    rows = []
    for task in TASKS:
        for tool, extra in ({"volatility": []} | TOOLS | TREND).items():
            g = logit(f, VOLATILITY + extra, f[task].to_numpy())
            rows.append({"task": task, "tool": tool, "column": "constant", "slope": g.slopes[0]})
            rows += [{"task": task, "tool": tool, "column": c, "low": g.low[k], "high": g.high[k], "mean": g.mean[k],
                      "sd": g.sd[k], "slope": g.slopes[k + 1]} for k, c in enumerate(g.columns)]
    return pd.DataFrame(rows)


def from_table(rows: pd.DataFrame, task: str, tool: str) -> Logit:
    d = rows[(rows["task"] == task) & (rows["tool"] == tool)]
    x = d[d["column"] != "constant"]
    return Logit(list(x["column"]), *(x[c].to_numpy() for c in ("low", "high", "mean", "sd")), d["slope"].to_numpy())


def out_of_fold(f: pd.DataFrame, columns: list[str], task: str) -> np.ndarray:
    """Chances for every fifth of the research sample from the other four, with a year left out around it."""
    month, chance = f["month_no"].to_numpy(), np.empty(len(f))
    fold = month * FOLDS // (month.max() + 1)
    for k in range(FOLDS):
        mine = fold == k
        near = (month >= month[mine].min() - EMBARGO) & (month <= month[mine].max() + EMBARGO)
        chance[mine] = logit(f[~near], columns, f.loc[~near, task].to_numpy()).chance(f[mine])
    return chance


def chances(f: pd.DataFrame, task: str, fitted: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Chance to break by volatility alone and with each tool: out of fold, or from models of another sample."""
    sets = {"volatility": []} | TOOLS | TREND
    if fitted is None:
        return {tool: out_of_fold(f, VOLATILITY + extra, task) for tool, extra in sets.items()}
    return {tool: from_table(fitted, task, tool).chance(f) for tool in sets}
