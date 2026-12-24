"""Block bootstrap over months, and p-values for several tests at once."""
import math

import numpy as np

from .config import BLOCK, DRAWS, SEED


def resamples(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap: ``draws`` rows of ``n`` positions."""
    starts = np.random.default_rng(seed).integers(0, n, (draws, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def monthly(values, month, months: int) -> np.ndarray:
    """Sum of ``values`` in every month of the sample."""
    out = np.zeros(months)
    np.add.at(out, np.asarray(month), np.asarray(values, dtype=float))
    return out


def ratio_draws(top: np.ndarray, bottom: np.ndarray, picks: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap draws of sum(top) / sum(bottom), whole months together."""
    picks = resamples(len(top)) if picks is None else picks
    return top[picks].sum(axis=1) / bottom[picks].sum(axis=1)


def summary(value: float, draws: np.ndarray, null: float = 0.0, sign: int = 1) -> dict[str, float]:
    """Estimate, 90% interval, and the one-sided p-value: the share of draws on the wrong side of ``null``."""
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return {"estimate": float(value), "lo90": float(lo), "hi90": float(hi),
            "p": float((sign * draws <= sign * null).mean())}


def ratio(top, bottom, null: float = 0.0, sign: int = 1) -> dict[str, float]:
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    return summary(top.sum() / bottom.sum(), ratio_draws(top, bottom), null, sign)


def holm(p) -> np.ndarray:
    """Holm's p-values: what is left after looking at all the tests together."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return out
