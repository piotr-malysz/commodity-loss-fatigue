"""Pole płynności ψ = m·e^{iφ} z notatki: amplituda to indeks spreadu, faza — faza cyklu ceny.

Moduł liczy indeks spreadu rynku (AR, CS albo EDGE), pole, analizę lead-lag w falkach Morleta oraz
„forensykę” estymatorów spreadu. Wynik w README: pole nie poprawia prognoz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .dane import Panel, Segmentation
from .falki import CWT, PhaseCoherence, morlet_cwt, phase_coherence, wrap
from .spread import (
    abdi_ranaldo_aggregated, alpha_to_spread, ar_moments, corwin_schultz, corwin_schultz_aggregated,
    cs_alpha, cs_moments, edge, signed_sqrt,
)
from .teoria import ewma_sigma

ESTIMATORS = ("ar", "cs", "edge")


@dataclass(frozen=True)
class LiquidityField:
    """Pole płynności: indeks spreadu m, zwroty rynku r, standaryzowane zwroty x (prędkość) i faza φ = Σx (poziom)."""
    dates: pd.DatetimeIndex
    spread: NDArray[np.float64]
    r: NDArray[np.float64]
    x: NDArray[np.float64]
    phi: NDArray[np.float64]
    estimator: str

    @property
    def psi(self) -> NDArray[np.complex128]:
        return self.spread * np.exp(1j * self.phi)


def _pairs(panel: Panel, segmentation: Segmentation | None) -> NDArray[np.bool_] | None:
    return None if segmentation is None else segmentation.pair_mask(panel.shape)


def market_returns(panel: Panel, valid: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
    """Zwroty rynku równych wag (średnia przekrojowa zwrotów ważnych par)."""
    r = panel.log_returns()[1:]
    if valid is not None:
        r = np.where(valid, r, np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(r, axis=1)


def spread_index(panel: Panel, estimator: str = "ar", valid: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
    """Przekrojowy indeks spreadu wybranym estymatorem."""
    o, h, l, c = panel.open, panel.high, panel.low, panel.close
    if estimator == "ar":
        return abdi_ranaldo_aggregated(h, l, c, valid=valid)
    if estimator == "cs":
        return corwin_schultz_aggregated(h, l, c, overnight=True, valid=valid)
    if estimator == "edge":
        return edge(o, h, l, c, valid=valid, axis=1, sign=True)
    raise ValueError(f"Nieznany estymator {estimator!r}; dostępne: {ESTIMATORS}")


def build_field(
    panel: Panel, segmentation: Segmentation | None = None, *, estimator: str = "ar", lam: float = 0.94,
) -> LiquidityField:
    """Buduje pole: x = r/σ_EWMA (wycentrowane), φ = skumulowane x, ψ = m·e^{iφ}."""
    valid = _pairs(panel, segmentation)
    m = spread_index(panel, estimator, valid)
    r = market_returns(panel, valid)
    ok = np.isfinite(m) & np.isfinite(r)
    first, last = np.flatnonzero(ok)[[0, -1]]
    sl = slice(first, last + 1)
    m, r = np.where(ok, m, 0.0)[sl], np.where(ok, r, 0.0)[sl]
    x = r / ewma_sigma(r, lam)
    x = x - x.mean()
    return LiquidityField(panel.dates[1:][sl], m, r, x, np.cumsum(x), estimator)


@dataclass(frozen=True)
class LeadLag:
    """Spójność fazowa w falkach i opóźnienia między spreadem a prędkością / poziomem ceny."""
    vs_velocity: PhaseCoherence
    vs_level: PhaseCoherence
    scalogram: CWT

    def summary(self, only_significant: bool = True) -> list[dict]:
        out = []
        pv, pl = self.vs_velocity, self.vs_level
        for i, P in enumerate(pv.periods):
            sig = bool(pv.significant[i])
            if only_significant and not sig:
                continue
            th_v, th_l = pv.phase[i], pl.phase[i]
            out.append(dict(
                period=float(P), significant=sig, R=float(pv.R[i]), R_threshold=float(pv.R_threshold[i]),
                phase_velocity_deg=float(np.degrees(th_v)),
                lag_velocity=float(pv.lag[i]),
                lead_vs_velocity_trough=float(wrap(th_v + np.pi) / (2 * np.pi) * P),
                phase_level_deg=float(np.degrees(th_l)),
                lag_level=float(pl.lag[i]),
                lead_vs_price_trough=float(wrap(th_l + np.pi) / (2 * np.pi) * P),
                R_level=float(pl.R[i]),
            ))
        return out


def default_periods(n: int, n_scales: int = 30, p_min: float = 8.0) -> NDArray[np.float64]:
    return np.geomspace(p_min, max(p_min * 2, n / 6), n_scales)


def lead_lag(
    field: LiquidityField, periods: NDArray | None = None, *, n_surrogates: int = 100, seed: int = 0,
    fc: float = 1.0, fb: float = 2.0,
) -> LeadLag:
    """Spójność fazowa spreadu z prędkością (x) i poziomem (φ) ceny w skalach falkowych; progi istotności z surogatów fazowych."""
    periods = default_periods(field.spread.size) if periods is None else np.asarray(periods)
    kw = dict(n_surrogates=n_surrogates, seed=seed, fc=fc, fb=fb)
    return LeadLag(
        vs_velocity=phase_coherence(field.spread, field.x, periods, **kw),
        vs_level=phase_coherence(field.spread, field.phi, periods, **kw),
        scalogram=morlet_cwt(field.psi, periods, fc=fc, fb=fb),
    )


def _corr(a: NDArray, b: NDArray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan


def estimator_forensics(panel: Panel, segmentation: Segmentation | None = None) -> dict:
    """Porównanie estymatorów spreadu: korelacja ze stresem rynku (|r_rynku|), udział ujemnych α, wpływ przycinania do zera i poziomy spreadu."""
    valid = _pairs(panel, segmentation)
    o, h, l, c = panel.open, panel.high, panel.low, panel.close
    stress = np.abs(market_returns(panel, valid))
    with np.errstate(invalid="ignore"):
        naive = np.nanmean(corwin_schultz(h, l, c, overnight=False, valid=valid), axis=1)
        per_pair = corwin_schultz(h, l, c, overnight=True, valid=valid)
        corrected = np.nanmean(per_pair, axis=1)
        agg = corwin_schultz_aggregated(h, l, c, overnight=True, valid=valid)
        ar = abdi_ranaldo_aggregated(h, l, c, valid=valid)
        ed = edge(o, h, l, c, valid=valid, axis=1)

        beta, gamma = cs_moments(h, l, c, overnight=True, valid=valid)
        alpha = cs_alpha(beta, gamma)
        month = pd.PeriodIndex(panel.dates[1:], freq="M")
        df = pd.DataFrame({"b": np.nanmean(beta, axis=1), "g": np.nanmean(gamma, axis=1), "s": stress, "M": month})
        mon = df.groupby("M").mean()
        cs_month = alpha_to_spread(cs_alpha(mon["b"].to_numpy(), mon["g"].to_numpy()))

        clipped_mean = float(np.nanmean(np.maximum(per_pair, 0.0)))
        cs_pooled = float(alpha_to_spread(cs_alpha(np.nanmean(beta), np.nanmean(gamma))))
        ar_pooled = float(signed_sqrt(np.nanmean(ar_moments(h, l, c, valid=valid))))
        edge_pooled = float(edge(o, h, l, c, valid=valid))
    agg_mean = float(np.nanmean(agg))
    return {
        "korelacja_ze_stresem": {
            "CS naiwny (dziennie, średnia spreadów)": _corr(naive, stress),
            "CS + korekta overnight": _corr(corrected, stress),
            "CS, momenty w przekroju": _corr(agg, stress),
            "CS, momenty w przekroju, miesięcznie": _corr(cs_month, mon["s"].to_numpy()),
            "Abdi–Ranaldo, momenty w przekroju": _corr(ar, stress),
            "EDGE, momenty w przekroju": _corr(ed, stress),
        },
        "udzial_ujemnych_alfa": float(np.nanmean(alpha < 0)),
        "przycinanie_zawyza_x": clipped_mean / agg_mean if agg_mean > 0 else None,
        "poziom_spreadu": {
            "CS przycięty do 0 (średnia spółko-dni)": clipped_mean,
            "CS, momenty uśrednione": cs_pooled,
            "Abdi–Ranaldo, momenty uśrednione": ar_pooled,
            "EDGE, momenty uśrednione": edge_pooled,
        },
        "udzial_ujemnych_dni_AR": float(np.nanmean(ar < 0)),
    }


def format_report(field: LiquidityField, ll: LeadLag, forensics: dict | None = None) -> str:
    lines = ["POLE PŁYNNOŚCI ψ = m·e^{iφ}",
             f"  estymator modułu: {field.estimator.upper()}, {field.spread.size} sesji, "
             f"dni z m < 0 (półobrót fazy): {np.mean(field.spread < 0):.0%}"]
    if forensics:
        lines.append("\n  Poziom spreadu (momenty uśrednione w całej próbie przed pierwiastkiem):")
        for k, v in forensics["poziom_spreadu"].items():
            lines.append(f"    {k:<42} {v:+.3%}")
        lines.append("\n  Forensyka estymatora — korelacja indeksu ze stresem |r| (powinna być > 0):")
        for k, v in forensics["korelacja_ze_stresem"].items():
            lines.append(f"    {k:<42} {v:+.2f}")
        lines.append(f"    udział spółko-dni z α < 0 (po korekcie overnight): {forensics['udzial_ujemnych_alfa']:.1%}")
        x = forensics["przycinanie_zawyza_x"]
        lines.append(f"    przycinanie ujemnych do zera zawyża średni spread {x:.1f}×" if x is not None else
                     "    indeks CS z uśrednionych momentów ≤ 0 — estymator poniżej progu detekcji")
    pv = ll.vs_velocity
    lines += ["", "  Falkowa analiza wzajemna spread ↔ cena (surogaty fazowe, poza strefą brzegową):",
              f"  {'okres':>6} {'R̄':>5} {'próg':>5} {'Δφ(x)':>7} {'lag(x)':>7} {'Δφ(φ)':>7} {'lag(φ)':>7}  szczyt spreadu vs dołek ceny"]
    for i, P in enumerate(pv.periods):
        th_l = ll.vs_level.phase[i]
        lead = wrap(th_l + np.pi) / (2 * np.pi) * P
        mark = "*" if pv.significant[i] else " "
        rel = f"{abs(lead):.0f} sesji {'przed' if lead > 0 else 'po'}" if np.isfinite(lead) else "—"
        lines.append(f"  {P:>6.0f} {pv.R[i]:>5.2f} {pv.R_threshold[i]:>5.2f} {np.degrees(pv.phase[i]):>+7.0f}"
                     f" {pv.lag[i]:>+7.1f} {np.degrees(th_l):>+7.0f} {ll.vs_level.lag[i]:>+7.1f}{mark} {rel}")
    lines += ["  (* = R̄ ponad progiem 95% surogatów; lag > 0 ⇔ spread wyprzedza; x — prędkość, φ — poziom ceny)",
              "  Uwaga: dołek prędkości x to moment najszybszego spadku; dołek ceny φ wypada ćwierć okresu później."]
    return "\n".join(lines)
