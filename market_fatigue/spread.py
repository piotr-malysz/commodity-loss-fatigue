"""Bid–ask spread estimators from daily prices: Corwin–Schultz (CS), Abdi–Ranaldo (AR) and EDGE (Ardia et al.).

CS rests on two range moments: β (sum of squared H/L ranges of two consecutive days) and γ (squared two-day
range). The `phase` module uses both moments as components of a complex vector.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SQRT2 = np.sqrt(2.0)
_K = 3.0 - 2.0 * SQRT2

Array = NDArray[np.float64]


def _log(*xs: Array) -> list[Array]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return [np.log(np.asarray(x, dtype=float)) for x in xs]


def _mask(a: Array, valid: NDArray[np.bool_] | None) -> Array:
    return a if valid is None else np.where(valid, a, np.nan)


def signed_sqrt(x: Array) -> Array:
    """sign(x)·√|x| — a sign-preserving square root (for negative moment estimates)."""
    return np.sign(x) * np.sqrt(np.abs(x))


def alpha_to_spread(alpha: Array) -> Array:
    """Spread S = 2·tanh(α/2) = 2(e^α − 1)/(e^α + 1) from the Corwin–Schultz parameter α."""
    return 2.0 * np.tanh(np.asarray(alpha, dtype=float) / 2.0)


def spread_to_alpha(S: Array) -> Array:
    """Inverse of `alpha_to_spread`: α = 2·artanh(S/2)."""
    return 2.0 * np.arctanh(np.asarray(S, dtype=float) / 2.0)


def cs_alpha(beta: Array, gamma: Array) -> Array:
    """α = (√β − √γ)/(√2 − 1) — the Corwin–Schultz α with β defined as a sum over two days."""
    return (np.sqrt(beta) - np.sqrt(gamma)) / (SQRT2 - 1.0)


def cs_alpha_original(beta: Array, gamma: Array) -> Array:
    """α as written in Corwin–Schultz (2012): (√(2β) − √β)/(3 − 2√2) − √(γ/(3 − 2√2))."""
    return (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)


def cs_moments(
    high: Array, low: Array, close: Array | None = None, *, overnight: bool = True,
    valid: NDArray[np.bool_] | None = None,
) -> tuple[Array, Array]:
    """Corwin–Schultz moments β, γ for each pair of consecutive sessions (the result has T−1 rows).

    With `overnight=True` the second day's range is shifted by the overnight gap (the correction from the CS paper),
    so that the gap between close and open is not mistaken for spread. `valid` masks pairs spanning two segments.
    """
    h, l = _log(high, low)
    h0, l0, h1, l1 = h[:-1], l[:-1], h[1:], l[1:]
    if overnight:
        if close is None:
            raise ValueError("The overnight correction needs closing prices.")
        (c,) = _log(close)
        c0 = c[:-1]
        with np.errstate(invalid="ignore"):
            shift = np.where(l1 > c0, l1 - c0, 0.0) + np.where(h1 < c0, h1 - c0, 0.0)
        h1, l1 = h1 - shift, l1 - shift
    beta = (h0 - l0) ** 2 + (h1 - l1) ** 2
    gamma = (np.fmax(h0, h1) - np.fmin(l0, l1)) ** 2
    return _mask(beta, valid), _mask(gamma, valid)


def corwin_schultz(
    high: Array, low: Array, close: Array | None = None, *, overnight: bool = True,
    clip: bool = False, valid: NDArray[np.bool_] | None = None,
) -> Array:
    """Daily CS spread for each pair of sessions; `clip=True` truncates negative values to zero."""
    beta, gamma = cs_moments(high, low, close, overnight=overnight, valid=valid)
    S = alpha_to_spread(cs_alpha(beta, gamma))
    return np.maximum(S, 0.0) if clip else S


def corwin_schultz_aggregated(
    high: Array, low: Array, close: Array | None = None, *, overnight: bool = True,
    valid: NDArray[np.bool_] | None = None, axis: int = 1,
) -> Array:
    """CS spread from moments averaged along `axis` (e.g. cross-sectionally over stocks)."""
    beta, gamma = cs_moments(high, low, close, overnight=overnight, valid=valid)
    with np.errstate(invalid="ignore"):
        return alpha_to_spread(cs_alpha(np.nanmean(beta, axis=axis), np.nanmean(gamma, axis=axis)))


def ar_moments(high: Array, low: Array, close: Array, *, valid: NDArray[np.bool_] | None = None) -> Array:
    """Abdi–Ranaldo moment: 4(c_t − η_t)(c_t − η_{t+1}), η = mean of log H and log L."""
    h, l, c = _log(high, low, close)
    eta = 0.5 * (h + l)
    return _mask(4.0 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:]), valid)


def abdi_ranaldo_aggregated(
    high: Array, low: Array, close: Array, *, valid: NDArray[np.bool_] | None = None, axis: int = 1,
) -> Array:
    """AR spread: signed_sqrt of the mean moment along `axis`."""
    with np.errstate(invalid="ignore"):
        return signed_sqrt(np.nanmean(ar_moments(high, low, close, valid=valid), axis=axis))


def edge(
    open_: Array, high: Array, low: Array, close: Array, *, valid: NDArray[np.bool_] | None = None,
    axis: int | None = None, sign: bool = True,
) -> Array | float:
    """EDGE estimator (Ardia, Guidotti, Kroencke 2024) from O, H, L, C; bit-for-bit consistent with the `bidask` package."""
    o, h, l, c = _log(open_, high, low, close)
    m = 0.5 * (h + l)
    h1, l1, c1, m1 = h[:-1], l[:-1], c[:-1], m[:-1]
    o, h, l, c, m = o[1:], h[1:], l[1:], c[1:], m[1:]
    if valid is not None:
        o = np.where(valid, o, np.nan)

    r1, r2, r3, r4, r5 = m - o, o - m1, m - c1, c1 - m1, o - c1
    nan = np.nan

    def ind(cond: Array, *xs: Array) -> Array:
        bad = np.zeros(cond.shape, dtype=bool)
        for x in xs:
            bad |= np.isnan(x)
        return np.where(bad, nan, cond.astype(float))

    tau = ind((h != l) | (l != c1), h, l, c1, o)
    po1, po2 = tau * ind(o != h, o, h), tau * ind(o != l, o, l)
    pc1, pc2 = tau * ind(c1 != h1, c1, h1), tau * ind(c1 != l1, c1, l1)
    for r in (r1, r2, r3, r4, r5):
        r[np.isnan(tau)] = nan

    kw = dict(axis=axis, keepdims=axis is not None)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = lambda a: np.nanmean(a, **kw)
        pt = mean(tau)
        po = mean(po1) + mean(po2)
        pc = mean(pc1) + mean(pc2)
        d1 = r1 - mean(r1) / pt * tau
        d3 = r3 - mean(r3) / pt * tau
        d5 = r5 - mean(r5) / pt * tau
        x1 = -4.0 / po * d1 * r2 - 4.0 / pc * d3 * r4
        x2 = -4.0 / po * d1 * r5 - 4.0 / pc * d5 * r4
        e1, e2 = mean(x1), mean(x2)
        v1, v2 = mean(x1**2) - e1**2, mean(x2**2) - e2**2
        vt = v1 + v2
        s2 = np.where(vt > 0, (v2 * e1 + v1 * e2) / vt, 0.5 * (e1 + e2))
        enough = (np.nansum(tau, **kw) >= 2) & (po > 0) & (pc > 0)
        s2 = np.where(enough, s2, nan)
    s = signed_sqrt(s2) if sign else np.sqrt(np.abs(s2))
    if axis is None:
        return float(s)
    return np.squeeze(s, axis=axis)
