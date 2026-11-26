"""Teoria pierwszego przejścia dla obsunięć logarytmicznej ceny w modelu dyfuzji (GBM).

Obsunięcie L (np. 10%) odpowiada głębokości D = −ln(1 − L) w log-cenie. Moduł daje średni czas do obsunięcia,
pełny rozkład tego czasu (przez odwrócenie transformaty Laplace'a metodą Talbota), kwantyle i korektę
dyskretnego monitoringu Broadiego–Glassermana–Kou.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

TRADING_DAYS = 252


def drawdown_depth(L: ArrayLike) -> NDArray[np.float64]:
    """Głębokość obsunięcia w log-cenie: D = −ln(1 − L) dla L ∈ (0, 1)."""
    L = np.asarray(L, dtype=float)
    if np.any((L <= 0) | (L >= 1)):
        raise ValueError("Obsunięcie L musi leżeć w (0, 1).")
    return -np.log1p(-L)


def _excess_factor(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Funkcja (eˣ − 1 − x)/(x²/2) ze stabilnym rozwinięciem Taylora przy |x| < 10⁻³."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs = x[small]
    out[small] = 1.0 + xs / 3.0 + xs * xs / 12.0 + xs**3 / 60.0
    xl = x[~small]
    with np.errstate(over="ignore", invalid="ignore"):
        out[~small] = (np.expm1(xl) - xl) / (0.5 * xl * xl)
    return out


def expected_drawdown_time(sigma: ArrayLike, D: ArrayLike, mu: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Średni czas do pierwszego obsunięcia o głębokość D (w sesjach).

    E[τ_D] = (D/σ)² · (e^{x} − 1 − x)/(x²/2),  x = 2μD/σ² (Taylor 1975). Dla μ = 0: E[τ_D] = (D/σ)².
    """
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    D = np.asarray(D, dtype=float)
    mu = np.asarray(mu, dtype=float)
    x = 2.0 * mu * D / sigma**2
    with np.errstate(over="ignore", invalid="ignore"):
        return (D / sigma) ** 2 * _excess_factor(x)


DISCRETE_SHIFT = 2 * 0.5826


def effective_depth(D: ArrayLike, sigma: ArrayLike, discrete: bool = True) -> NDArray[np.float64]:
    """Efektywna głębokość przy dziennym monitoringu: D + 2β·σ, β = −ζ(½)/√(2π) ≈ 0,5826.

    Korekta BGK działa dwukrotnie: dyskretnie obserwowane maksimum jest zaniżone, a próg zostaje przestrzelony.
    """
    D = np.asarray(D, dtype=float)
    return D + DISCRETE_SHIFT * np.asarray(sigma, dtype=float) if discrete else D


def drawdown_laplace(s: ArrayLike, sigma: ArrayLike, D: ArrayLike, mu: ArrayLike = 0.0) -> NDArray:
    """Transformata Laplace'a E[e^{−sτ_D}] czasu do obsunięcia dla dyfuzji z dryfem μ (Lehoczky 1977)."""
    s = np.asarray(s)
    sigma = np.asarray(sigma, dtype=float)
    D = np.asarray(D, dtype=float)
    g = np.asarray(mu, dtype=float) / sigma**2
    d = np.sqrt(g * g + 2.0 * s / sigma**2 + 0j)
    with np.errstate(over="ignore", invalid="ignore"):
        return 2.0 * d * np.exp(-(g + d) * D) / ((d - g) + (d + g) * np.exp(-2.0 * d * D))


_TALBOT_M = 32
_k = np.arange(1, _TALBOT_M)
_theta = _k * np.pi / _TALBOT_M
_cot = 1.0 / np.tan(_theta)
_TALBOT_NODE = _theta * (_cot + 1j)
_TALBOT_W = 1.0 + 1j * (_theta + (_theta * _cot - 1.0) * _cot)


def drawdown_cdf(t: ArrayLike, sigma: ArrayLike, D: ArrayLike, mu: ArrayLike = 0.0) -> NDArray[np.float64]:
    """P(τ_D ≤ t) — odwrócenie transformaty metodą stałego Talbota (Abate–Valkó 2004, M = 32)."""
    t, sigma, D, mu = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (t, sigma, D, mu)))
    r = 2.0 * _TALBOT_M / (5.0 * np.maximum(t, 1e-12))
    s = r[..., None] * _TALBOT_NODE
    F = drawdown_laplace(s, sigma[..., None], D[..., None], mu[..., None]) / s
    with np.errstate(over="ignore", invalid="ignore"):
        tail = np.real(np.exp(t[..., None] * s) * F * _TALBOT_W).sum(axis=-1)
        F0 = np.real(drawdown_laplace(r, sigma, D, mu)) / r
        out = (r / _TALBOT_M) * (0.5 * F0 * np.exp(r * t) + tail)
    out = np.where(t <= 0, 0.0, out)
    return np.clip(np.nan_to_num(out, nan=1.0), 0.0, 1.0)


def drawdown_quantile(q: float, sigma: ArrayLike, D: ArrayLike, mu: ArrayLike = 0.0, iters: int = 60) -> NDArray:
    """Kwantyl q czasu do obsunięcia (bisekcja na skali logarytmicznej); ∞, gdy P(τ_D < ∞) < q."""
    sigma, D, mu = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (sigma, D, mu)))
    scale = (D / sigma) ** 2
    lo, hi = np.log(1e-4 * scale), np.log(1e4 * scale)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = drawdown_cdf(np.exp(mid), sigma, D, mu) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    out = np.exp(0.5 * (lo + hi))
    return np.where(drawdown_cdf(np.exp(np.log(1e4 * scale)), sigma, D, mu) < q, np.inf, out)


def fatigue_limit(mu: float, D: float) -> float:
    """„Granica zmęczenia”: σ* = √(2μD) — poniżej niej przy dodatnim dryfie średni czas do obsunięcia rośnie wykładniczo."""
    return float(np.sqrt(2.0 * mu * D)) if mu > 0 else 0.0


def basquin_life(sigma: ArrayLike, C: float, m: float) -> NDArray[np.float64]:
    """Prawo Basquina N = C·σ^{−m} (krzywa Wöhlera): oczekiwana „żywotność” przy amplitudzie σ."""
    return C * np.asarray(sigma, dtype=float) ** (-m)


def ewma_sigma(r: ArrayLike, lam: float = 0.94, init_window: int = 20) -> NDArray[np.float64]:
    """Zmienność EWMA (RiskMetrics, λ = 0,94) liczona przyczynowo; wartość w t nie używa r_t."""
    r = np.asarray(r, dtype=float)
    finite = r[np.isfinite(r)]
    if finite.size == 0:
        return np.full_like(r, np.nan)
    var = float(np.mean(finite[:init_window] ** 2)) or float(np.mean(finite**2))
    out = np.empty_like(r)
    for t, rt in enumerate(r):
        out[t] = var
        if np.isfinite(rt):
            var = lam * var + (1.0 - lam) * rt * rt
    return np.sqrt(out)


def miner_damage(r: ArrayLike, L: float, mu: float = 0.0, sigma: ArrayLike | None = None) -> NDArray[np.float64]:
    """Skumulowane „uszkodzenie” Minera: Σ 1/E[τ_D(σ_t)] — reguła liniowego sumowania uszkodzeń."""
    r = np.asarray(r, dtype=float)
    s = np.abs(r) if sigma is None else np.asarray(sigma, dtype=float)
    life = expected_drawdown_time(s, drawdown_depth(L), mu)
    with np.errstate(divide="ignore"):
        inc = np.where(np.isfinite(s), 1.0 / life, 0.0)
    return np.cumsum(inc)
