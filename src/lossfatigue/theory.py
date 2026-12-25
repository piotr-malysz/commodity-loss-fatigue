"""When does a random walk first lose D from its best value? First passage of the drawdown of a diffusion.

This is the life of a specimen in a market without memory and with constant volatility. A loss of L from the best price
is a depth of D = -ln(1 - L) in log price."""
import numpy as np

DISCRETE_SHIFT = 2 * 0.5826     # Broadie, Glasserman and Kou (1997): once for the missed high, once for the overshoot
MEDIAN = 0.7575                 # median life over mean life without drift


def drawdown_depth(limit):
    """Depth in log price of a loss of ``limit`` from the best price."""
    limit = np.asarray(limit, dtype=float)
    if np.any((limit <= 0) | (limit >= 1)):
        raise ValueError("A loss limit must lie between 0 and 1.")
    return -np.log1p(-limit)


def _excess_factor(x):
    """(exp(x) - 1 - x) / (x^2 / 2), by its series where x is small."""
    x = np.asarray(x, dtype=float)
    near = np.abs(x) < 1e-3
    safe = np.where(near, 1.0, x)
    with np.errstate(over="ignore", invalid="ignore"):
        exact = (np.expm1(safe) - safe) / (0.5 * safe * safe)
    return np.where(near, 1 + x / 3 + x * x / 12 + x**3 / 60, exact)


def expected_life(sigma, depth, mu=0.0):
    """Mean number of sessions until the first loss of ``depth`` (Taylor 1975). Without drift it is (depth / sigma)^2:
    Wöhler's curve of a random walk, with a slope of 2."""
    sigma, depth = np.maximum(np.asarray(sigma, dtype=float), 1e-12), np.asarray(depth, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        return (depth / sigma) ** 2 * _excess_factor(2 * np.asarray(mu, dtype=float) * depth / sigma**2)


def endurance_limit(mu, depth):
    """Volatility a session below which a drift of ``mu`` heals faster than volatility damages: from there down the mean
    life grows exponentially and no longer with the square."""
    return np.sqrt(2 * np.maximum(np.asarray(mu, dtype=float), 0) * depth)


def effective_depth(depth, sigma):
    """Depth of the continuous problem that matches a loss looked at once a session."""
    return np.asarray(depth, dtype=float) + DISCRETE_SHIFT * np.asarray(sigma, dtype=float)


def life_laplace(s, sigma, depth, mu=0.0):
    """Laplace transform of the life, E[exp(-s N)] (Lehoczky 1977)."""
    s, sigma, depth = np.asarray(s), np.asarray(sigma, dtype=float), np.asarray(depth, dtype=float)
    g = np.asarray(mu, dtype=float) / sigma**2
    d = np.sqrt(g * g + 2 * s / sigma**2 + 0j)
    with np.errstate(over="ignore", invalid="ignore"):
        return 2 * d * np.exp(-(g + d) * depth) / ((d - g) + (d + g) * np.exp(-2 * d * depth))


_M = 32
_THETA = np.arange(1, _M) * np.pi / _M
_NODE = _THETA * (1 / np.tan(_THETA) + 1j)
_WEIGHT = 1 + 1j * (_THETA + (_THETA / np.tan(_THETA) - 1) / np.tan(_THETA))


def failure_chance(sessions, sigma, depth, mu=0.0):
    """Chance that the loss is reached within ``sessions``: the transform inverted by Talbot's method (Abate and Valkó
    2004)."""
    t, sigma, depth, mu = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (sessions, sigma, depth, mu)))
    r = 2 * _M / (5 * np.maximum(t, 1e-12))
    s = r[..., None] * _NODE
    f = life_laplace(s, sigma[..., None], depth[..., None], mu[..., None]) / s
    with np.errstate(over="ignore", invalid="ignore"):
        rest = np.real(np.exp(t[..., None] * s) * f * _WEIGHT).sum(axis=-1)
        out = r / _M * (0.5 * np.real(life_laplace(r, sigma, depth, mu)) / r * np.exp(r * t) + rest)
    return np.clip(np.nan_to_num(np.where(t <= 0, 0.0, out), nan=1.0), 0.0, 1.0)
