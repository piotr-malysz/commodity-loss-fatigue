"""Phase spread in polar form — rebuilding S_w with a measured phase instead of a constant one.

The Corwin–Schultz moments form the vector  Z = e^{−iπ/4}(√β + i√γ) = A·e^{iφ},  and the classic
α = −(2 + √2)·A·sin φ. For a pure diffusion E β = E γ, so the direction π/4 is the diffusion direction, and the
phase φ measures the departure from it (spread: φ < 0; trend and gaps: φ > 0). The modulus A = √(β + γ) is the
range energy (volatility).

The module also builds two other “phases”: the phase of the quarterly cycle of the amplitude (a causal Morlet
integral and a seasonal index) and a directional phase (downside reach vs upside reach). All features are causal.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import Panel, Segmentation
from .spread import cs_moments

Array = NDArray[np.float64]
QUARTER_SESSIONS = 63
QUARTER_DAYS = 365.25 / 4.0


def _ewm(a: Array, tau: float) -> Array:
    """Causal exponential mean along the time axis, time constant `tau` sessions, NaN skipped."""
    return pd.DataFrame(a).ewm(alpha=1 - np.exp(-1 / tau), ignore_na=True, min_periods=max(3, int(tau))).mean().to_numpy()


def _day_mask(pairs: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """(T, K) mask of days with a valid return: `pair_mask` shifted by one row (day t ↔ pair t−1, t)."""
    return np.vstack([np.zeros((1, pairs.shape[1]), bool), pairs])


def cs_vector(panel: Panel, segmentation: Segmentation, *, overnight: bool = True) -> tuple[Array, Array]:
    """Moments β, γ aligned to the panel calendar (first row NaN); `overnight` as in `cs_moments`."""
    pairs = segmentation.pair_mask(panel.shape)
    beta, gamma = cs_moments(panel.high, panel.low, panel.close, overnight=overnight, valid=pairs)
    pad = np.full((1, panel.shape[1]), np.nan)
    return np.vstack([pad, beta]), np.vstack([pad, gamma])


def polar(beta: Array, gamma: Array) -> tuple[Array, Array]:
    """Polar form of the vector Z: modulus A = √(β + γ) and angle φ = atan2(√γ − √β, √γ + √β)."""
    sb, sg = np.sqrt(beta), np.sqrt(gamma)
    return np.sqrt(beta + gamma), np.arctan2(sg - sb, sg + sb)


def alpha_from_polar(A: Array, phi: Array) -> Array:
    """Recovers the Corwin–Schultz α from the polar form: α = −(2 + √2)·A·sin φ (identity to 10⁻¹⁶)."""
    return -(2.0 + np.sqrt(2.0)) * A * np.sin(phi)


def polar_smoothed(beta: Array, gamma: Array, tau: float) -> tuple[Array, Array]:
    """Polar form from EWMA-smoothed moments (τ sessions) — the angle of the means, not the mean of the angles."""
    return polar(_ewm(beta, tau), _ewm(gamma, tau))


def flip_share(beta: Array, gamma: Array, tau: float) -> Array:
    """Smoothed share of days with γ > β (“half-turns” of the vector past the diffusion axis)."""
    with np.errstate(invalid="ignore"):
        neg = np.where(np.isfinite(beta) & np.isfinite(gamma), (gamma > beta).astype(float), np.nan)
    return _ewm(neg, tau)


def scaling_phase(panel: Panel, segmentation: Segmentation, n: int, tau: float) -> tuple[Array, Array]:
    """Angle of the vector from the n-day range against the sum of daily ranges — a range analogue of the variance ratio."""
    day = _day_mask(segmentation.pair_mask(panel.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        lh, ll, lc = np.log(panel.high), np.log(panel.low), np.log(panel.close)
    prev = np.vstack([np.full((1, lc.shape[1]), np.nan), lc[:-1]])
    hi = np.where(day, np.fmax(lh, prev), np.nan)
    lo = np.where(day, np.fmin(ll, prev), np.nan)
    hi_n = pd.DataFrame(hi).rolling(n, min_periods=n).max().to_numpy()
    lo_n = pd.DataFrame(lo).rolling(n, min_periods=n).min().to_numpy()
    beta = pd.DataFrame((hi - lo) ** 2).rolling(n, min_periods=n).sum().to_numpy()
    return polar_smoothed(beta, (hi_n - lo_n) ** 2, tau)


def direction_phase(panel: Panel, segmentation: Segmentation, tau: float) -> Array:
    """Directional phase: angle of the vector (upside reach², downside reach²) relative to the previous close."""
    day = _day_mask(segmentation.pair_mask(panel.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        lh, ll, lc = np.log(panel.high), np.log(panel.low), np.log(panel.close)
    prev = np.vstack([np.full((1, lc.shape[1]), np.nan), lc[:-1]])
    up = np.where(day, np.fmax(lh, prev) - prev, np.nan)
    dn = np.where(day, prev - np.fmin(ll, prev), np.nan)
    return polar(_ewm(up * up, tau), _ewm(dn * dn, tau))[1]


def semivariance_phase(r: Array, tau: float) -> Array:
    """Semivariance phase: angle of the vector (smoothed r²⁺, smoothed r²⁻)."""
    ok = np.isfinite(r)
    pos = np.where(ok, np.where(r > 0, r * r, 0.0), np.nan)
    neg = np.where(ok, np.where(r < 0, r * r, 0.0), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return polar(_ewm(pos, tau), _ewm(neg, tau))[1]


def relative_amplitude(a: Array, window: int = 252, clip: float = 10.0, min_stocks: int = 10) -> Array:
    """Relative amplitude: the value divided by the cross-sectional median of the day, then by the stock's own
    rolling mean (window `window`). Removes the common market level and the stock level; clipped to [0, clip].
    """
    ok = np.isfinite(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(a, axis=1, keepdims=True)
    med = np.where(ok.sum(axis=1, keepdims=True) >= min_stocks, med, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a / med
        own = pd.DataFrame(x).rolling(window, min_periods=window // 2).mean().to_numpy()
        out = np.clip(x / own, 0.0, clip)
    return np.where(np.isfinite(out), out, np.nan)


def cycle_resultant(x: Array, period: float = QUARTER_SESSIONS, sigma: float = 3 * QUARTER_SESSIONS,
                    length: int = 8 * QUARTER_SESSIONS, min_count: int = 4 * QUARTER_SESSIONS) -> NDArray[np.complex128]:
    """Causal Morlet integral at period `period` (default: a quarter = 63 sessions).

    A one-sided Gaussian window of width `sigma` reaches only into the past. The `leak` term subtracts the
    contribution of the window itself (an admissibility correction with missing data). Result: the complex cycle
    amplitude normalized by the window weight; NaN when the window holds fewer than `min_count` observations.
    """
    k = np.arange(length)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    kern = g * np.exp(-2j * np.pi * k / period)
    ok = np.isfinite(x)
    x0 = np.where(ok, x, 0.0)
    okf = ok.astype(float)
    T = x.shape[0]
    num = np.empty(x.shape, dtype=complex)
    leak = np.empty(x.shape, dtype=complex)
    den = np.empty(x.shape)
    wsum = np.empty(x.shape)
    cnt = np.empty(x.shape)
    ones = np.ones(length)
    for j in range(x.shape[1]):
        num[:, j] = np.convolve(x0[:, j], kern)[:T]
        den[:, j] = np.convolve(x0[:, j], g)[:T]
        leak[:, j] = np.convolve(okf[:, j], kern)[:T]
        wsum[:, j] = np.convolve(okf[:, j], g)[:T]
        cnt[:, j] = np.convolve(okf[:, j], ones)[:T]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = (num - den / wsum * leak) / den
    return np.where((cnt >= min_count) & (den > 0), C, np.nan)


def seasonal_index(x: Array, dates: pd.DatetimeIndex, width: int, *, forward: bool, quarters: int = 8,
                   min_share: float = 0.6) -> Array:
    """Seasonal index: the mean of `x` over windows of `width` sessions falling exactly 1…`quarters` quarters
    earlier (by calendar date). `forward=True` takes the window *after* the date q quarters ago — i.e. “what
    happened at the same point of the cycle back then” — but only from the past (hi − 1 ≤ t).
    """
    T, K = x.shape
    ok = np.isfinite(x)
    cs = np.vstack([np.zeros((1, K)), np.cumsum(np.where(ok, x, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, K)), np.cumsum(ok, axis=0)])
    total = np.zeros((T, K))
    count = np.zeros((T, K))
    t = np.arange(T)
    for q in range(1, quarters + 1):
        j = np.searchsorted(dates.values, (dates - pd.Timedelta(days=round(q * QUARTER_DAYS))).values, side="left")
        lo, hi = (j + 1, j + width + 1) if forward else (j - width + 1, j + 1)
        good = (dates - pd.Timedelta(days=round(q * QUARTER_DAYS)) >= dates[0]) & (lo >= 0) & (hi - 1 <= t)
        lo_c, hi_c = np.clip(lo, 0, T), np.clip(hi, 0, T)
        total += np.where(good[:, None], cs[hi_c] - cs[lo_c], 0.0)
        count += np.where(good[:, None], cn[hi_c] - cn[lo_c], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = total / count
    return np.where(count >= min_share * quarters * width, out, np.nan)


def phase_columns(panel: Panel, segmentation: Segmentation, *, carrier: str = "modulus",
                  r: Array | None = None) -> dict[str, Array]:
    """All phase features for the search (`phase_search`): ln A, angles φ at several scales, half-turns,
    directional phases, the Morlet cycle and seasonal indices. `carrier` selects the cycle carrier: the modulus
    without gap correction (`modulus`), the modulus with correction (`modulus_cs`) or the old |S_w| (`Sw`).
    """
    beta, gamma = cs_vector(panel, segmentation, overnight=True)
    cols: dict[str, Array] = {}
    for tau in (22, 66):
        A, phi = polar_smoothed(beta, gamma, tau)
        with np.errstate(divide="ignore", invalid="ignore"):
            cols[f"ln_A_{tau}"] = np.log(A)
        cols[f"phase_cs_{tau}"] = phi
    cols["half_turns_22"] = flip_share(beta, gamma, 22)
    beta_r, gamma_r = cs_vector(panel, segmentation, overnight=False)
    energy = beta_r + gamma_r
    with np.errstate(divide="ignore", invalid="ignore"):
        for w in (1, 5, 22):
            m = pd.DataFrame(energy).rolling(w, min_periods=max(1, (w + 1) // 2)).mean().to_numpy()
            cols[f"ln_A_h{w}"] = 0.5 * np.log(np.where(m > 0, m, np.nan))
    for tau in (22, 66):
        cols[f"phase_raw_{tau}"] = polar_smoothed(beta_r, gamma_r, tau)[1]
    for n in (5, 22):
        cols[f"phase_n{n}_22"] = scaling_phase(panel, segmentation, n, 22)[1]

    for tau in (22, 66):
        cols[f"phase_asym_{tau}"] = direction_phase(panel, segmentation, tau)
    if r is not None:
        cols["phase_semi_22"] = semivariance_phase(r, 22)

    if carrier == "modulus":
        a = np.sqrt(energy)
    elif carrier == "modulus_cs":
        a = polar(beta, gamma)[0]
    elif carrier == "Sw":
        with np.errstate(invalid="ignore"):
            alpha = alpha_from_polar(*polar(beta, gamma))
            a = np.abs(2.0 * np.tanh(alpha * np.exp(1j * np.pi / 4) / 2.0))
    else:
        raise ValueError(carrier)
    x = relative_amplitude(a)
    C = cycle_resultant(x)
    cols["cycle_re"], cols["cycle_im"] = C.real, C.imag
    with np.errstate(divide="ignore", invalid="ignore"):
        for q in (4, 8):
            cols[f"season_fwd_q{q}"] = np.clip(np.log(seasonal_index(x, panel.dates, 21, forward=True, quarters=q)), -1.5, 1.5)
            cols[f"season_back_q{q}"] = np.clip(np.log(seasonal_index(x, panel.dates, 22, forward=False, quarters=q)), -1.5, 1.5)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in cols.items()}
