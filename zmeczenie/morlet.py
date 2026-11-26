"""Cechy z przyczynowej całki Morleta (energie w skalach i faza cyklu) i ich backtest.

Wersja dwustronna z Kartki C jest liczona wyłącznie jako przestroga: połowa wagi jej okna leży po dniu
prognozy, więc jej „zysk” to przeciek z przyszłości (`check_integral` to pokazuje).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import falki
from .prognoza import (
    Backtest, Features, _fit_spec, failure_labels, rolling_mean, verdict_of,
)
from .teoria import drawdown_depth

Array = NDArray[np.float64]
MAIN = "MORLET"


def scales_for(H: int) -> list[float]:
    return sorted({8.0, H / 2.0, float(H), 2.0 * H})


def morlet_features(f: Features, H: int, *, causal: bool = True, fc: float = 1.0, fb: float = 2.0,
                    truncate: float = 3.0, prefix: str = "") -> dict[str, Array]:
    """Energie Morleta w skalach z `scales_for(H)` oraz znormalizowana faza cyklu przy okresie H."""
    r = np.nan_to_num(f.r)
    p = np.cumsum(r, axis=0)
    alive = np.isfinite(f.logp)
    periods = scales_for(H)
    W, c = falki.morlet_filter(r, periods, fc=fc, fb=fb, truncate=truncate, causal=causal)
    feats: dict[str, Array] = {}
    for P, w, ci in zip(periods, W, c):
        e = np.abs(w) ** 2 / ci
        win = int(max(P, 21))
        e_s = rolling_mean(np.where(alive, e, np.nan), win, min_count=win // 2)
        feats[f"{prefix}lnE_{P:g}"] = np.log(e_s + 1e-12)
    Wp, _ = falki.morlet_filter(p, [float(H)], fc=fc, fb=fb, truncate=truncate, causal=causal)
    wp = Wp[0]
    scale = np.sqrt(rolling_mean(np.where(alive, np.abs(wp) ** 2, np.nan), 2 * H, min_count=H))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = wp / scale
    feats[f"{prefix}cykl_re"] = np.clip(z.real, -5, 5)
    feats[f"{prefix}cykl_im"] = np.clip(z.imag, -5, 5)
    K = int(np.ceil(truncate * np.sqrt(fb / 2.0) * max(periods) * fc))
    hist = np.cumsum(alive, axis=0)
    for k in feats:
        feats[k] = np.where(alive & (hist > K), feats[k], np.nan)
    return feats


def specs_for(H: int, with_two_sided: bool) -> dict[str, tuple[str, ...]]:
    """Warianty cech Morleta do backtestu (z wersją dwustronną oznaczoną ⚠, gdy `with_two_sided`)."""
    E = tuple(f"lnE_{P:g}" for P in scales_for(H))
    cyc = ("cykl_re", "cykl_im")
    s = {
        "Morlet: energie": E,
        MAIN: E + cyc,
        "σ + MORLET": ("ln_sigma60",) + E + cyc,
    }
    if with_two_sided:
        s["dwustronna (notatka) ⚠"] = tuple("ds_" + c for c in E + cyc)
    return s


def run_morlet_backtest(
    f: Features, L: float, H: int, *, step: int = 5, refit: int = 63, burn_in: int = 756,
    warmup: int = 260, ridge: float = 1.0, with_two_sided: bool = True,
) -> Backtest:
    T, K = f.logp.shape
    D = float(drawdown_depth(L))
    origins = np.arange(warmup, T - H, step)
    Y = failure_labels(f, origins, H, D)
    feats = morlet_features(f, H)
    if with_two_sided:
        feats.update(morlet_features(f, H, causal=False, prefix="ds_"))
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = {"ln_sigma60": np.log(f.sigma60[origins])}
    cov.update({k: v[origins] for k, v in feats.items()})
    valid = np.isfinite(Y) & np.all([np.isfinite(v) for v in cov.values()], axis=0)
    rows_o = np.broadcast_to(origins[:, None], Y.shape)[valid]
    y = Y[valid]
    C = {k: v[valid] for k, v in cov.items()}
    specs = specs_for(H, with_two_sided)

    names = ("klimatologia", "logit σ") + tuple(specs)
    preds = {m: np.full(y.size, np.nan) for m in names}
    for tau in range(burn_in, T - H, refit):
        test = (rows_o >= tau) & (rows_o < tau + refit)
        train = rows_o + H <= tau
        if not test.any() or train.sum() < 500 or y[train].sum() < 20:
            continue
        preds["klimatologia"][test] = y[train].mean()
        preds["logit σ"][test] = _fit_spec(C, y, ("ln_sigma60",), train, test, ridge)
        for name, cols in specs.items():
            preds[name][test] = _fit_spec(C, y, cols, train, test, ridge)
    keep = np.isfinite(preds["klimatologia"])
    return Backtest(L=L, H=H, dates=f.dates[rows_o[keep]], y=y[keep],
                    p={m: v[keep] for m, v in preds.items()}, origin=rows_o[keep], step=step)


def check_integral(phi: Array | None = None) -> list[str]:
    """Trzy kontrole notatki: mapa e^{iφ} rozbija cykl na harmoniczne, falka analityczna nie widzi opadającej fazy, a dwustronne okno ma połowę wagi w przyszłości."""
    out = []
    n, t = 4000, np.arange(4000)
    P = np.geomspace(4, 400, 120)

    def peak(sig):
        cw = falki.morlet_cwt(sig, P)
        pw = np.where(cw.reliable(), np.abs(cw.coef) ** 2, 0).sum(1)
        return P[np.argmax(pw)], pw[(P > 80) & (P < 125)].sum() / pw.sum()

    out.append("  1) Mapa e^{iφ}: cykl ceny φ = A·sin(2πt/100) — gdzie skalogram widzi szczyt:")
    for A in (0.5, 3.0, 10.0):
        pk, share = peak(np.exp(1j * A * np.sin(2 * np.pi * t / 100)))
        out.append(f"     A = {A:>4}: szczyt przy okresie {pk:.0f} (moc w paśmie 80–125: {share:.0%})")
    if phi is not None and phi.size > 200:
        w = np.lib.stride_tricks.sliding_window_view(phi, 100)
        out.append(f"     w danych mediana std(φ) w oknie 100 sesji = {np.median(w.std(axis=1)):.1f} rad → reżim nieliniowy")
    pos = np.mean(np.abs(falki.morlet_cwt(np.exp(2j * np.pi * t / 50), [50]).coef[0, 500:-500]) ** 2)
    neg = np.mean(np.abs(falki.morlet_cwt(np.exp(-2j * np.pi * t / 50), [50]).coef[0, 500:-500]) ** 2)
    out.append(f"  2) Falka analityczna: moc dla fazy rosnącej {pos:.1f}, dla opadającej {neg:.1e} — spadki niewidoczne")
    h, off, _ = falki.morlet_kernel(63, causal=False)
    w = np.abs(h)
    out.append(f"  3) Dwustronność: w dniu b {w[off + 1:].sum() / w.sum():.0%} wagi okna pada na przyszłość (P = 63)")
    hc, _, _ = falki.morlet_kernel(63, causal=True)
    out.append(f"     wersja przyczynowa: 0% wagi w przyszłości, |Σh| = {abs(hc.sum()):.1e} (dopuszczalna)")
    return out


def format_report(bts: list[Backtest], checks: list[str], split: int = 2017) -> str:
    lines = ["CAŁKA MORLETA — SPRAWDZENIE I PREDYKTOR", "", "Sprawdzenie całki z Kartki C:", *checks, "",
             "Zmiany: całka przyczynowa + liniowo na danych spółki + skale 8, H/2, H, 2H + cechy energii i cyklu.",
             f"Model zgłoszony z góry: „{MAIN}” — logit WYŁĄCZNIE na cechach z całki Morleta.", ""]
    for bt in bts:
        sc = bt.scores()
        lines += [f"  Zadanie: obsunięcie ≥ {bt.L:.0%} w ciągu {bt.H} sesji — {bt.y.size} prognoz "
                  f"({bt.dates.min().year}–{bt.dates.max().year}), częstość {bt.y.mean():.1%}",
                  f"  {'model':<26} {'log-loss':>9} {'Brier':>8} {'skill LL':>9} {'AUC':>6}"]
        for m, r in sc.iterrows():
            lines.append(f"  {m:<26} {r.log_loss:>9.4f} {r.brier:>8.4f} {r.skill_ll:>+9.1%} {r.auc:>6.3f}")
        lines.append("  vs „logit σ” (Δ log-loss > 0 = lepszy; CI95 z bootstrapu blokowego):")
        for m in [k for k in bt.p if k not in ("klimatologia", "logit σ")]:
            parts = []
            for lab, kw in (("całość", {}), (f"do {split - 1}", {"until": split}), (f"od {split}", {"since": split})):
                c = bt.compare(m, "logit σ", **kw)
                parts.append(f"{lab}: {c['rel_gain']:+.1%} [{c['ci95'][0]:+.4f}; {c['ci95'][1]:+.4f}] {verdict_of(c)}")
            lines.append(f"    {m:<26} " + " | ".join(parts))
        lines.append("")
    lines.append("  ⚠ wersja dwustronna korzysta z danych z przyszłości — jej wynik NIE jest prognozą,")
    lines.append("    pokazuje tylko, jak bardzo całka z notatki „oszukuje”, gdy użyć jej wprost.")
    return "\n".join(lines)


def verdict(bts: list[Backtest]) -> list[dict]:
    return [dict(L=bt.L, H=bt.H, **bt.compare(MAIN, "logit σ")) for bt in bts]


def run(panel, segmentation, *, zadania=((0.10, 21), (0.10, 63), (0.20, 126)), step=5, refit=63,
        burn_in=756, phi: Array | None = None, log=print) -> tuple[list[Backtest], str]:
    from .prognoza import build_features
    f = build_features(panel, segmentation)
    bts = []
    for L, H in zadania:
        log(f"▸ backtest Morleta L={L:.0%} H={H} …")
        bts.append(run_morlet_backtest(f, L, H, step=step, refit=refit, burn_in=burn_in))
    return bts, format_report(bts, check_integral(phi))
