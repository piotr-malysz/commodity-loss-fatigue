"""Fatigue of a position: Wöhler's curve, Miner's rule and rainflow counting.

A position is a specimen. Its stress is the volatility of its market, it breaks once it has lost a set amount from its
best value, and its life is the number of sessions until then."""
from collections import deque
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import log_ndtr, ndtr, ndtri

from .config import LIMITS, MONTH, RUN_OUT, YEAR
from .prices import Panel
from .theory import drawdown_depth, effective_depth, failure_chance

SIDES = (1, -1)


# Wöhler's curve

@dataclass(frozen=True)
class Curve:
    """ln N = a - m ln(stress) + scatter * e, with stress = volatility a session / depth of the limit."""
    a: float
    m: float
    scatter: float

    def life(self, stress, share: float = 0.5):
        """Sessions after which ``share`` of the positions are broken."""
        return np.exp(self.a + self.scatter * ndtri(share)) * np.asarray(stress, dtype=float) ** -self.m

    def chance(self, sessions, stress):
        """Share of the positions that break within ``sessions``."""
        return ndtr((np.log(sessions) - self.a + self.m * np.log(stress)) / self.scatter)


def steady_vol(p: Panel) -> np.ndarray:
    """The volatility a session that sets the stress: recent and of the past year, equal parts of variance."""
    return np.sqrt((p.vol**2 + p.year_vol**2) / 2)


def lives(p: Panel, limits=LIMITS, run_out: int = RUN_OUT) -> pd.DataFrame:
    """Positions opened at every month end in every market, long and short, until they break or run out."""
    path, sigma, parts = p.path, steady_vol(p), []
    for month, a in enumerate(p.ends[:-1]):
        ok = np.flatnonzero(p.live[a] & np.isfinite(sigma[a]))
        z = path[a:a + run_out + 1, ok] - path[a, ok]
        for side in SIDES:
            loss = np.maximum.accumulate(side * z, axis=0) - side * z
            for limit in limits:
                depth = float(drawdown_depth(limit))
                hit = loss >= depth
                broke = hit.any(axis=0)
                parts.append(pd.DataFrame({
                    "month": month, "market": ok, "side": side, "limit": limit, "sigma": sigma[a, ok],
                    "stress": sigma[a, ok] / depth, "life": np.where(broke, hit.argmax(axis=0), len(z) - 1),
                    "broke": broke, "watched": len(z) - 1}))
    return pd.concat(parts, ignore_index=True)


def fit(e: pd.DataFrame) -> Curve:
    """Maximum likelihood with run-outs: a position that never broke counts as a life longer than it was watched."""
    x, y = np.log(e["stress"].to_numpy()), np.log(np.maximum(e["life"].to_numpy(), 1))
    broke = e["broke"].to_numpy()

    def loss(theta):
        a, m, log_s = theta
        s = np.exp(log_s)
        z = (y - a + m * x) / s
        tail = log_ndtr(-z)
        density = -0.5 * z * z - 0.5 * np.log(2 * np.pi)
        slope = np.where(broke, -z, -np.exp(density - tail))        # of the log likelihood, by z
        value = np.where(broke, density - log_s, tail).sum()
        return -value, np.array([slope.sum() / s, -(slope * x).sum() / s, (slope * z).sum() + broke.sum()])

    a, m, log_s = optimize.minimize(loss, [y.mean(), 2.0, 0.0], jac=True, method="L-BFGS-B").x
    return Curve(float(a), float(m), float(np.exp(log_s)))


def random_walk_chance(e: pd.DataFrame, sessions: int) -> np.ndarray:
    """Chance to break within ``sessions`` for a random walk with the same volatility, looked at once a session."""
    sigma, depth = e["sigma"].to_numpy(), e["sigma"].to_numpy() / e["stress"].to_numpy()
    return failure_chance(sessions, sigma, effective_depth(depth, sigma), -e["side"].to_numpy() * sigma**2 / 2)


# Miner's rule

@dataclass
class Damage:
    """Months of the sample in rows, positions in columns: every market long, then every market short. Units are the
    variance of a day when the position was opened."""
    damage: np.ndarray
    squares: np.ndarray         # growth of the squared loss from the best value
    adding: np.ndarray          # cost of holding more in proportion to the loss
    broken: pd.DataFrame
    opened: int

    @property
    def total(self) -> float:
        """Miner's sum at failure: 1 if losses have no memory, below 1 if they feed on themselves."""
        return self.damage.sum() / self.squares.sum()


def miner(p: Panel, depth: float, delay: int = 0) -> Damage:
    """Damage of positions that are held one after another until each has lost ``depth`` monthly volatilities.

    With x a day's gain and Y the loss from the best value, both in units of the volatility before the position was
    opened, a day does damage x^2, less the square of what goes beyond the old best. Then the squared loss grows by the
    damage minus 2 Y x, and without memory the last term is zero on average: whatever volatility does, the damage adds
    up to the squared loss. ``delay`` is the number of sessions until a holder reacts to the loss."""
    count = len(p.markets)
    side = np.repeat(SIDES, count)
    r = np.tile(p.r, 2) * side
    sigma, ready = np.tile(p.vol, 2), np.tile(p.live & np.isfinite(p.vol), 2)
    limit, month = depth * np.sqrt(MONTH), p.month_of(np.arange(len(p.days)))
    out = Damage(*(np.zeros((p.months, 2 * count)) for _ in range(3)), pd.DataFrame(), 0)
    held, since = np.zeros(2 * count, bool), np.zeros(2 * count, int)
    unit, loss, broken = np.ones(2 * count), np.zeros(2 * count), []
    known = deque([np.zeros(2 * count) for _ in range(delay + 1)], delay + 1)
    for t in range(p.first, len(p.days)):
        new = ~held & ready[t - 1]
        if new.any():
            held |= new
            unit[new], loss[new], since[new] = sigma[t - 1, new], 0.0, t - 1
            for past in known:
                past[new] = 0.0
            out.opened += int(new.sum())
        x = np.where(held, np.nan_to_num(r[t]) / unit, 0.0)
        beyond, after = np.maximum(x - loss, 0.0), np.maximum(loss - x, 0.0)
        out.damage[month[t]] += x * x - beyond * beyond
        out.squares[month[t]] += after * after - loss * loss
        known.append(loss.copy())
        out.adding[month[t]] -= 2 * known[0] * x
        loss = after
        fell = held & (loss >= limit)
        if fell.any():
            broken.append(np.column_stack([np.flatnonzero(fell), since[fell], np.full(fell.sum(), t)]))
            held &= ~fell
    rows = np.concatenate(broken) if broken else np.empty((0, 3), int)
    out.broken = pd.DataFrame({"market": rows[:, 0] % count, "side": side[rows[:, 0]], "opened": rows[:, 1],
                               "life": rows[:, 2] - rows[:, 1]})
    return out


def repaired_damage(path: np.ndarray, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Miner's damage since the last failure, as a share of the squared limit, and the sessions since then. A failure
    repairs the position; its own session still counts."""
    depth = float(drawdown_depth(limit))
    square = np.vstack([np.zeros(path.shape[1]), np.diff(path, axis=0)]) ** 2
    damage, age = np.zeros(path.shape), np.zeros(path.shape)
    best, total, sessions = path[0].copy(), np.zeros(path.shape[1]), np.zeros(path.shape[1])
    for t in range(len(path)):
        total, sessions = total + square[t], sessions + 1
        best = np.maximum(best, path[t])
        damage[t], age[t] = total / depth**2, sessions
        fell = best - path[t] >= depth
        total[fell], sessions[fell], best[fell] = 0.0, 0.0, path[t][fell]
    return damage, age


# Rainflow counting

def turning_points(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The start of a path and its highs and lows, and the session on which each is known: the one after it."""
    move = pd.Series(np.sign(np.diff(x))).replace(0, np.nan).ffill().fillna(0).to_numpy()
    turn = np.flatnonzero((move[1:] != move[:-1]) & (move[1:] != 0) & (move[:-1] != 0)) + 1
    return x[np.r_[0, turn]], np.r_[0, turn + 1]


def rainflow(points, times) -> tuple[list[tuple[int, float, float]], list[float]]:
    """Three-point rainflow counting of ASTM E1049 as a stream: (session, range, count) of every cycle or half cycle on
    the day it closes, and the points that are still open."""
    still, closed = [], []
    for x, t in zip(points, times, strict=True):
        still.append(float(x))
        while len(still) >= 3:
            last, before = abs(still[-1] - still[-2]), abs(still[-2] - still[-3])
            if last < before:
                break
            if len(still) == 3:
                closed.append((int(t), before, 0.5))
                still.pop(0)
            else:
                closed.append((int(t), before, 1.0))
                del still[-3:-1]
    return closed, still


def count_cycles(points) -> list[tuple[float, float]]:
    """(range, count) of a finished history: the closed cycles, then half a cycle for each range left open."""
    closed, still = rainflow(points, range(len(points)))
    return [(size, n) for _, size, n in closed] + [(abs(b - a), 0.5) for a, b in pairwise(still)]


def cycles(p: Panel, window: int = YEAR, big: float = 5.0) -> dict[str, np.ndarray]:
    """The past year of every market in cycles: the damage-equivalent range of Eurocode 3 for the two slopes of its
    curve, 3 and 5, in logs, and the number of cycles wider than ``big`` daily volatilities."""
    path = p.path
    sums = {name: np.zeros(path.shape) for name in ("m3", "m5", "big")}
    for j in range(path.shape[1]):
        closed, _ = rainflow(*turning_points(path[:, j]))
        if closed:
            t, size, n = (np.array(c) for c in zip(*closed, strict=True))
            t = np.minimum(t, len(path) - 1)
            np.add.at(sums["m3"][:, j], t, n * size**3)
            np.add.at(sums["m5"][:, j], t, n * size**5)
            np.add.at(sums["big"][:, j], t, n * (size >= big * p.vol[t, j]))
    mean = {k: pd.DataFrame(v).rolling(window, min_periods=window // 2).mean().to_numpy() for k, v in sums.items()}
    with np.errstate(divide="ignore"):
        return {"range3": np.log(mean["m3"]) / 3, "range5": np.log(mean["m5"]) / 5,
                "big": np.log1p(window * mean["big"])}
