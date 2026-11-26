"""Falki: ciągła transformata Morleta, spójność fazowa z surogatami, jądra przyczynowe (Morlet, Paul, DOG, Haar, Laplace)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CWT:
    coef: NDArray[np.complex128]
    periods: NDArray[np.float64]
    scales: NDArray[np.float64]
    coi: NDArray[np.float64]

    def reliable(self) -> NDArray[np.bool_]:
        return self.periods[:, None] <= self.coi[None, :]

    def power(self, rectify: bool = True) -> NDArray[np.float64]:
        p = np.abs(self.coef) ** 2
        return p / self.scales[:, None] if rectify else p


def morlet_cwt(
    x: ArrayLike, periods: ArrayLike, *, fc: float = 1.0, fb: float = 2.0, dt: float = 1.0,
) -> CWT:
    """Ciągła transformata Morleta przez FFT ze stożkiem wpływu (dwustronna — tylko do diagnozy, nie do prognozy)."""
    x = np.asarray(x)
    if not np.all(np.isfinite(x)):
        raise ValueError("Sygnał zawiera NaN/inf — usuń lub uzupełnij braki przed CWT.")
    periods = np.asarray(periods, dtype=float)
    n = x.size
    npad = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.fft(x - x.mean(), npad)
    f = np.fft.fftfreq(npad, dt)
    scales = periods * fc
    kernel = np.sqrt(scales / dt)[:, None] * np.exp(-(np.pi**2) * fb * (scales[:, None] * f[None, :] - fc) ** 2)
    coef = np.fft.ifft(X[None, :] * kernel, axis=1)[:, :n]
    edge = np.minimum(np.arange(n), np.arange(n)[::-1]) * dt
    coi = edge / (np.sqrt(fb) * fc)
    return CWT(coef, periods, scales, coi)


def phase_surrogate(x: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
    """Surogat z losowymi fazami Fouriera — zachowuje widmo mocy, niszczy zależności fazowe."""
    x = np.asarray(x, dtype=float)
    n = x.size
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0.0, 2.0 * np.pi, X.size)
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n) + x.mean()


@dataclass(frozen=True)
class PhaseCoherence:
    periods: NDArray[np.float64]
    phase: NDArray[np.float64]
    R: NDArray[np.float64]
    n_points: NDArray[np.int64]
    R_threshold: NDArray[np.float64]

    @property
    def lag(self) -> NDArray[np.float64]:
        return self.phase / (2.0 * np.pi) * self.periods

    @property
    def significant(self) -> NDArray[np.bool_]:
        with np.errstate(invalid="ignore"):
            return self.R > self.R_threshold


def _coherence(Wx: CWT, Wy: CWT, min_points: int) -> tuple[NDArray, NDArray, NDArray]:
    wxy = np.where(Wx.reliable(), Wx.coef * np.conj(Wy.coef), 0.0)
    cnt = Wx.reliable().sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(wxy != 0, wxy / np.abs(wxy), 0.0)
        R = np.abs(unit.sum(axis=1)) / cnt
    phase = np.angle(wxy.sum(axis=1))
    few = cnt < min_points
    return np.where(few, np.nan, phase), np.where(few, np.nan, R), cnt


def phase_coherence(
    x: ArrayLike, y: ArrayLike, periods: ArrayLike, *, n_surrogates: int = 100, q: float = 0.95,
    seed: int = 0, fc: float = 1.0, fb: float = 2.0, min_points: int = 50,
) -> PhaseCoherence:
    periods = np.asarray(periods, dtype=float)
    Wy = morlet_cwt(y, periods, fc=fc, fb=fb)
    phase, R, cnt = _coherence(morlet_cwt(x, periods, fc=fc, fb=fb), Wy, min_points)
    thr = np.full_like(R, np.nan)
    if n_surrogates > 0:
        rng = np.random.default_rng(seed)
        Rs = np.array([
            _coherence(morlet_cwt(phase_surrogate(x, rng), periods, fc=fc, fb=fb), Wy, min_points)[1]
            for _ in range(n_surrogates)
        ])
        thr = np.quantile(Rs, q, axis=0)
    return PhaseCoherence(periods, phase, R, cnt, thr)


def morlet_kernel(
    period: float, *, fc: float = 1.0, fb: float = 2.0, truncate: float = 3.0, causal: bool = True,
) -> tuple[NDArray[np.complex128], int, float]:
    a = period * fc
    K = int(np.ceil(truncate * np.sqrt(fb / 2.0) * a))
    k = np.arange(0 if causal else -K, K + 1)
    g = np.exp(-(k / a) ** 2 / fb)
    h = np.exp(2j * np.pi * fc * k / a) * g / np.sqrt(np.pi * fb)
    if causal:
        h = h - (h.sum() / g.sum()) * g
    return h, (0 if causal else K), float(np.sum(np.abs(h) ** 2) / a)


def morlet_filter(
    x: ArrayLike, periods: ArrayLike, *, fc: float = 1.0, fb: float = 2.0, truncate: float = 3.0,
    causal: bool = True,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Filtr Morleta dla zadanych okresów; `causal=True` używa wyłącznie przeszłości."""
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    X2 = x[:, None] if squeeze else x
    T = X2.shape[0]
    out, cs = [], []
    for P in np.atleast_1d(periods):
        h, off, c = morlet_kernel(float(P), fc=fc, fb=fb, truncate=truncate, causal=causal)
        nfft = 1 << int(np.ceil(np.log2(T + h.size)))
        y = np.fft.ifft(np.fft.fft(X2, nfft, axis=0) * np.fft.fft(h, nfft)[:, None], axis=0)
        out.append(y[off : off + T] / np.sqrt(float(P) * fc))
        cs.append(c)
    W = np.stack(out)
    return (W[..., 0] if squeeze else W), np.array(cs)


KERNELS = ("morlet", "paul", "dog", "haar", "laplace")


def kernel(kind: str, period: float, *, causal: bool = True) -> tuple[NDArray[np.complex128], int, float]:
    """Jądro całki (morlet, paul, dog, haar, laplace): przyczynowe z korektą dopuszczalności (Σh = 0) albo dwustronne; zwraca (h, przesunięcie, normę)."""
    if kind == "morlet":
        h, off, _ = morlet_kernel(period, causal=causal)
        return h, off, float(np.sum(np.abs(h) ** 2))
    if kind == "haar":
        n = max(2, 2 * int(round(period / 2)))
        k = np.arange(0 if causal else -n // 2, n if causal else n // 2)
        lag = k if causal else k + n // 2
        h = np.where(lag < n // 2, 1.0, -1.0).astype(complex)
        return h, (0 if causal else n // 2), float(n)
    if kind == "laplace":
        tau = period / (2 * np.pi)
        k = np.arange(0, int(np.ceil(10 * tau)) + 1)
        h = np.exp(-k / tau).astype(complex)
        if not causal:
            h = np.concatenate([h[:0:-1], h])
            return h, k.size - 1, float(np.sum(np.abs(h) ** 2))
        return h, 0, float(np.sum(np.abs(h) ** 2))
    if kind == "paul":
        m = 4
        a = period * (2 * m + 1) / (4 * np.pi)
        K = int(np.ceil(8 * a))
        k = np.arange(0 if causal else -K, K + 1)
        u = -k / a
        h = np.conj((1 - 1j * u) ** (-(m + 1)))
        env = (1 + u * u) ** (-(m + 1) / 2)
    elif kind == "dog":
        a = period * np.sqrt(2.5) / (2 * np.pi)
        K = int(np.ceil(5 * a))
        k = np.arange(0 if causal else -K, K + 1)
        u = -k / a
        h = ((1 - u * u) * np.exp(-u * u / 2)).astype(complex)
        env = np.exp(-u * u / 2)
    else:
        raise ValueError(f"Nieznane jądro {kind!r}; dostępne: {KERNELS}")
    if causal:
        h = h - (h.sum() / env.sum()) * env
    off = 0 if causal else K
    return h, off, float(np.sum(np.abs(h) ** 2))


def integral_transform(
    x: ArrayLike, periods: ArrayLike, kind: str, *, causal: bool = True,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Splot szeregu z jądrem `kernel` wzdłuż osi czasu."""
    x = np.asarray(x)
    X2 = x[:, None] if x.ndim == 1 else x
    T = X2.shape[0]
    out, cs = [], []
    for P in np.atleast_1d(periods):
        h, off, c = kernel(kind, float(P), causal=causal)
        nfft = 1 << int(np.ceil(np.log2(T + h.size)))
        y = np.fft.ifft(np.fft.fft(X2, nfft, axis=0) * np.fft.fft(h, nfft)[:, None], axis=0)
        out.append(y[off : off + T])
        cs.append(c)
    W = np.stack(out)
    return (W[..., 0] if x.ndim == 1 else W), np.array(cs)


def wrap(angle: ArrayLike) -> NDArray[np.float64]:
    """Zawija kąt do przedziału (−π, π]."""
    a = np.asarray(angle, dtype=float)
    return np.pi - np.mod(np.pi - a, 2.0 * np.pi)
