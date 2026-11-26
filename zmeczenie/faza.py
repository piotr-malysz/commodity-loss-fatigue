"""Spread fazowy w postaci biegunowej — przebudowa S_w z fazą mierzoną zamiast stałej.

Momenty Corwina–Schultza tworzą wektor  Z = e^{−iπ/4}(√β + i√γ) = A·e^{iφ},  a klasyczne
α = −(2 + √2)·A·sin φ. Dla czystej dyfuzji E β = E γ, więc kierunek π/4 to kierunek dyfuzji, a faza φ mierzy
odejście od niego (spread: φ < 0; trend i luki: φ > 0). Moduł A = √(β + γ) to energia zakresu (zmienność).

Moduł buduje też dwie inne „fazy”: fazę cyklu kwartalnego amplitudy (przyczynowa całka Morleta i indeks
sezonowy) oraz fazę kierunkową (zasięg w dół wobec zasięgu w górę). Wszystkie cechy są przyczynowe.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .dane import Panel, Segmentation
from .spread import cs_moments

Array = NDArray[np.float64]
QUARTER_SESSIONS = 63
QUARTER_DAYS = 365.25 / 4.0


def _ewm(a: Array, tau: float) -> Array:
    """Przyczynowa średnia wykładnicza wzdłuż osi czasu, stała czasowa `tau` sesji, NaN pomijane."""
    return pd.DataFrame(a).ewm(alpha=1 - np.exp(-1 / tau), ignore_na=True, min_periods=max(3, int(tau))).mean().to_numpy()


def _day_mask(pairs: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Maska (T, K) dni z ważnym zwrotem: `pair_mask` przesunięta o jeden wiersz (dzień t ↔ para t−1, t)."""
    return np.vstack([np.zeros((1, pairs.shape[1]), bool), pairs])


def cs_vector(panel: Panel, segmentation: Segmentation, *, overnight: bool = True) -> tuple[Array, Array]:
    """Momenty β, γ wyrównane do kalendarza panelu (pierwszy wiersz NaN); `overnight` jak w `cs_moments`."""
    pairs = segmentation.pair_mask(panel.shape)
    beta, gamma = cs_moments(panel.high, panel.low, panel.close, overnight=overnight, valid=pairs)
    pad = np.full((1, panel.shape[1]), np.nan)
    return np.vstack([pad, beta]), np.vstack([pad, gamma])


def polar(beta: Array, gamma: Array) -> tuple[Array, Array]:
    """Postać biegunowa wektora Z: moduł A = √(β + γ) i kąt φ = atan2(√γ − √β, √γ + √β)."""
    sb, sg = np.sqrt(beta), np.sqrt(gamma)
    return np.sqrt(beta + gamma), np.arctan2(sg - sb, sg + sb)


def alpha_from_polar(A: Array, phi: Array) -> Array:
    """Odtwarza α Corwina–Schultza z postaci biegunowej: α = −(2 + √2)·A·sin φ (tożsamość do 10⁻¹⁶)."""
    return -(2.0 + np.sqrt(2.0)) * A * np.sin(phi)


def polar_smoothed(beta: Array, gamma: Array, tau: float) -> tuple[Array, Array]:
    """Postać biegunowa z momentów wygładzonych EWMA (τ sesji) — kąt ze średnich, nie średnia kątów."""
    return polar(_ewm(beta, tau), _ewm(gamma, tau))


def flip_share(beta: Array, gamma: Array, tau: float) -> Array:
    """Wygładzony udział dni z γ > β („półobroty” wektora za oś dyfuzji)."""
    with np.errstate(invalid="ignore"):
        neg = np.where(np.isfinite(beta) & np.isfinite(gamma), (gamma > beta).astype(float), np.nan)
    return _ewm(neg, tau)


def scaling_phase(panel: Panel, segmentation: Segmentation, n: int, tau: float) -> tuple[Array, Array]:
    """Kąt wektora z zakresu n-dniowego wobec sumy zakresów dziennych — zakresowy odpowiednik ilorazu wariancji."""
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
    """Faza kierunkowa: kąt wektora (zasięg w górę², zasięg w dół²) względem poprzedniego zamknięcia."""
    day = _day_mask(segmentation.pair_mask(panel.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        lh, ll, lc = np.log(panel.high), np.log(panel.low), np.log(panel.close)
    prev = np.vstack([np.full((1, lc.shape[1]), np.nan), lc[:-1]])
    up = np.where(day, np.fmax(lh, prev) - prev, np.nan)
    dn = np.where(day, prev - np.fmin(ll, prev), np.nan)
    return polar(_ewm(up * up, tau), _ewm(dn * dn, tau))[1]


def semivariance_phase(r: Array, tau: float) -> Array:
    """Faza z semiwariancji: kąt wektora (wygładzone r²⁺, wygładzone r²⁻)."""
    ok = np.isfinite(r)
    pos = np.where(ok, np.where(r > 0, r * r, 0.0), np.nan)
    neg = np.where(ok, np.where(r < 0, r * r, 0.0), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return polar(_ewm(pos, tau), _ewm(neg, tau))[1]


def relative_amplitude(a: Array, window: int = 252, clip: float = 10.0, min_stocks: int = 10) -> Array:
    """Amplituda względna: wartość podzielona przez medianę przekroju danego dnia, a potem przez własną
    średnią kroczącą spółki (okno `window`). Usuwa wspólny poziom rynku i poziom spółki; obcięta do [0, clip].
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
    """Przyczynowa całka Morleta przy okresie `period` (domyślnie kwartał = 63 sesje).

    Jednostronne okno gaussowskie o szerokości `sigma` sięga tylko w przeszłość. Człon `leak` odejmuje wkład
    samego okna (korekta dopuszczalności przy brakach danych). Wynik: zespolona amplituda cyklu znormalizowana
    przez wagę okna; NaN, gdy w oknie jest mniej niż `min_count` obserwacji.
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
    """Indeks sezonowy: średnia `x` w oknach o szerokości `width` sesji, wypadających dokładnie 1…`quarters`
    kwartałów wcześniej (po dacie kalendarzowej). `forward=True` bierze okno *po* dacie sprzed q kwartałów —
    czyli „co działo się w ten sam moment cyklu wtedy” — ale wyłącznie z przeszłości (hi − 1 ≤ t).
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


def phase_columns(panel: Panel, segmentation: Segmentation, *, carrier: str = "modul",
                  r: Array | None = None) -> dict[str, Array]:
    """Wszystkie cechy fazowe dla szukania (`szukanie_fazy`): ln A, kąty φ w kilku skalach, półobroty,
    fazy kierunkowe, cykl Morleta i indeksy sezonowe. `carrier` wybiera nośnik cyklu: moduł bez korekty luki
    (`modul`), moduł z korektą (`modul_cs`) albo stary |S_w| (`Sw`).
    """
    beta, gamma = cs_vector(panel, segmentation, overnight=True)
    cols: dict[str, Array] = {}
    for tau in (22, 66):
        A, phi = polar_smoothed(beta, gamma, tau)
        with np.errstate(divide="ignore", invalid="ignore"):
            cols[f"ln_A_{tau}"] = np.log(A)
        cols[f"faza_cs_{tau}"] = phi
    cols["polobroty_22"] = flip_share(beta, gamma, 22)
    beta_r, gamma_r = cs_vector(panel, segmentation, overnight=False)
    energy = beta_r + gamma_r
    with np.errstate(divide="ignore", invalid="ignore"):
        for w in (1, 5, 22):
            m = pd.DataFrame(energy).rolling(w, min_periods=max(1, (w + 1) // 2)).mean().to_numpy()
            cols[f"ln_A_h{w}"] = 0.5 * np.log(np.where(m > 0, m, np.nan))
    for tau in (22, 66):
        cols[f"faza_raw_{tau}"] = polar_smoothed(beta_r, gamma_r, tau)[1]
    for n in (5, 22):
        cols[f"faza_n{n}_22"] = scaling_phase(panel, segmentation, n, 22)[1]

    for tau in (22, 66):
        cols[f"faza_asym_{tau}"] = direction_phase(panel, segmentation, tau)
    if r is not None:
        cols["faza_semi_22"] = semivariance_phase(r, 22)

    if carrier == "modul":
        a = np.sqrt(energy)
    elif carrier == "modul_cs":
        a = polar(beta, gamma)[0]
    elif carrier == "Sw":
        with np.errstate(invalid="ignore"):
            alpha = alpha_from_polar(*polar(beta, gamma))
            a = np.abs(2.0 * np.tanh(alpha * np.exp(1j * np.pi / 4) / 2.0))
    else:
        raise ValueError(carrier)
    x = relative_amplitude(a)
    C = cycle_resultant(x)
    cols["cykl_re"], cols["cykl_im"] = C.real, C.imag
    with np.errstate(divide="ignore", invalid="ignore"):
        for q in (4, 8):
            cols[f"sezon_naprzod_q{q}"] = np.clip(np.log(seasonal_index(x, panel.dates, 21, forward=True, quarters=q)), -1.5, 1.5)
            cols[f"sezon_wstecz_q{q}"] = np.clip(np.log(seasonal_index(x, panel.dates, 22, forward=False, quarters=q)), -1.5, 1.5)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in cols.items()}
