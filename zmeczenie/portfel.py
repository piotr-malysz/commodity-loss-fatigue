"""Dywersyfikacja: tożsamość N·σ_p² = 1 + (N − 1)ρ̄, mod rynkowy i krawędzie Marczenki–Pastura."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def standardize(R: NDArray[np.float64]) -> NDArray[np.float64]:
    """Standaryzuje kolumny zwrotów (średnia 0, wariancja 1)."""
    return (R - R.mean(axis=0)) / R.std(axis=0, ddof=1)


@dataclass(frozen=True)
class Diversification:
    """Wynik Kartki A: ρ̄, obie strony tożsamości N·σ_p² = 1 + (N − 1)ρ̄, λ_max, krawędź MP i liczba sygnałów."""
    N: int
    T: int
    rho_bar: float
    lhs: float
    rhs: float
    lambda_max: float
    mp_edge: float
    n_signal: int

    def report(self) -> str:
        return "\n".join([
            "KARTKA A — DYWERSYFIKACJA I MOD RYNKOWY",
            f"  N = {self.N} spółek, T = {self.T} sesji, ρ̄ = {self.rho_bar:.4f}",
            f"  N·σ_p² = {self.lhs:.6f}   1 + (N−1)ρ̄ = {self.rhs:.6f}   różnica {abs(self.lhs - self.rhs):.1e}",
            f"  λ_max = {self.lambda_max:.2f}  (mod rynkowy; model stałego ρ daje {self.rhs:.2f})",
            f"  krawędź Marczenki–Pastura λ₊ = {self.mp_edge:.3f}; wartości własne ponad szumem: {self.n_signal}",
        ])


def marchenko_pastur_edges(q: float) -> tuple[float, float]:
    """Krawędzie widma Marczenki–Pastura dla q = N/T."""
    return (1.0 - np.sqrt(q)) ** 2, (1.0 + np.sqrt(q)) ** 2


def clip_correlation(C: NDArray[np.float64], T: int) -> tuple[NDArray[np.float64], int]:
    """Czyści macierz korelacji: wartości własne poniżej krawędzi λ₊ są uśredniane; zwraca macierz i liczbę sygnałów."""
    N = C.shape[0]
    w, V = np.linalg.eigh(C)
    lam_plus = marchenko_pastur_edges(N / T)[1]
    noise = w < lam_plus
    if noise.any():
        w = w.copy()
        w[noise] = w[noise].mean()
    Cc = (V * w) @ V.T
    d = np.sqrt(np.diag(Cc))
    return Cc / np.outer(d, d), int((~noise).sum())


def diversification(R: NDArray[np.float64]) -> Diversification:
    """Pełna analiza dywersyfikacji dla macierzy zwrotów."""
    R = np.asarray(R, dtype=float)
    if not np.all(np.isfinite(R)):
        raise ValueError("Macierz zwrotów musi być kompletna (bez NaN).")
    T, N = R.shape
    X = standardize(R)
    C = np.corrcoef(X, rowvar=False)
    rho_bar = (C.sum() - N) / (N * (N - 1))
    lhs = N * X.mean(axis=1).var(ddof=1)
    w = np.linalg.eigvalsh(C)
    lam_plus = marchenko_pastur_edges(N / T)[1]
    return Diversification(N, T, float(rho_bar), float(lhs), float(1 + (N - 1) * rho_bar),
                           float(w[-1]), float(lam_plus), int((w > lam_plus).sum()))


def complete_returns(log_returns: NDArray[np.float64], min_coverage: float = 1.0) -> NDArray[np.float64]:
    """Zwroty spółek z pokryciem co najmniej `min_coverage`, a z nich tylko sesje bez braków."""
    r = log_returns[1:]
    keep = np.isfinite(r).mean(axis=0) >= min_coverage
    r = r[:, keep]
    return r[np.isfinite(r).all(axis=1)]
