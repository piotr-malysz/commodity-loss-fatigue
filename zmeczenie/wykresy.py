"""Rysunki raportów (matplotlib): krzywa Wöhlera, skan progu, backtesty, pole płynności."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from .pole import LeadLag, LiquidityField
from .teoria import TRADING_DAYS, expected_drawdown_time
from .wohler import WohlerResult, theory_median

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def _plain_log(ax, axis: str = "both") -> None:
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for name in ("x", "y") if axis == "both" else (axis,):
        a = getattr(ax, f"{name}axis")
        a.set_major_formatter(fmt)
        a.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_wohler(res: WohlerResult, path: Path) -> Path:
    row = res.main
    eps, fit = row.episodes, row.fit
    D = eps.D
    fig, ax = plt.subplots(figsize=(8, 5.6))
    f = eps.failed
    ax.scatter(eps.duration[f], 100 * eps.sigma[f], s=6, c=MUTED, alpha=0.45, lw=0,
               label=f"awarie: {f.sum()} epizodów (obsunięcie ≥ {row.L:.0%})")
    ax.scatter(eps.duration[~f], 100 * eps.sigma[~f], s=14, marker=">", c=SERIES[1], alpha=0.6, lw=0,
               label=f"przeżycia / runout → ({(~f).sum()})")
    b = fit.bins
    ok = np.isfinite(b.km_median)
    ax.scatter(b.km_median[ok], 100 * b.center[ok], s=60, c=SERIES[0], edgecolor=SURFACE, lw=2, zorder=5,
               label="mediana Kaplana–Meiera w binach σ")
    s_lo = np.nanquantile(eps.sigma, 0.005)
    s = np.geomspace(s_lo, np.nanmax(eps.sigma), 200)
    ax.plot(D**2 / s**2, 100 * s, ls="--", c=SERIES[2], label="teoria m = 2 (bez dryfu): N = D²/σ²")
    star = res.sigma_star
    knee = f", kolano σ* = {star:.2%}/dz." if star > 0 else ", μ̂ ≤ 0: brak kolana"
    ax.plot(expected_drawdown_time(s, D, res.mu), 100 * s, ls=":", c=INK2,
            label=f"średnia z dryfem μ̂ = {res.mu * TRADING_DAYS:.1%}/rok{knee}")
    ax.plot(theory_median(s, D, res.mu), 100 * s, ls="-.", c=SERIES[0], lw=1.4,
            label="MEDIANA teorii (dryf + dzienny monitoring) — porównywalna z KM")
    if np.isfinite(fit.m):
        sf = np.geomspace(*fit.sigma_range, 50)
        ax.plot(fit.life(sf), 100 * sf, c=INK, lw=1.6,
                label=f"dopasowanie Basquina: m̂ = {fit.m:.2f} [{row.ci[0]:.2f}; {row.ci[1]:.2f}]")
    ax.set(xscale="log", yscale="log", xlabel=f"N — sesje do „zniszczenia” (obsunięcie ≥ {row.L:.0%})",
           ylabel="amplituda naprężeń σ [%/dzień]",
           title="Krzywa Wöhlera rynku — test prawa Basquina N = C·σ⁻ᵐ (C = D², D = −ln(1−L))")
    ax.set_xlim(left=max(1, np.nanmin(eps.duration[eps.duration > 0]) * 0.8))
    ax.set_ylim(100 * s_lo * 0.9, 100 * np.nanmax(eps.sigma) * 1.1)
    if 0 < star and s_lo < star:
        ax.axhline(100 * star, c=INK2, lw=0.8, alpha=0.6)
        ax.annotate(f"granica zmęczenia σ* = √(2μD) = {star:.2%}/dz. ({star * np.sqrt(TRADING_DAYS):.0%} rocznie)",
                    (ax.get_xlim()[1], 100 * star), xytext=(-4, 4), textcoords="offset points",
                    ha="right", fontsize=8, color=INK2)
    _plain_log(ax)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, frameon=True, edgecolor=GRID)
    return _save(fig, path)


def fig_threshold(res: WohlerResult, path: Path) -> Path:
    fig, (a, bx) = plt.subplots(1, 2, figsize=(11, 4.4))
    L = np.array([r.L for r in res.rows]) * 100
    m = np.array([r.m for r in res.rows])
    lo = np.array([r.ci[0] for r in res.rows])
    hi = np.array([r.ci[1] for r in res.rows])
    if all(r.m_gbm.size for r in res.rows):
        g = np.array([np.nanmean(r.m_gbm) for r in res.rows])
        gs = np.array([np.nanstd(r.m_gbm) for r in res.rows])
        a.fill_between(L, g - 2 * gs, g + 2 * gs, color=GRID, label="benchmark GBM, ta sama procedura (±2σ)")
        a.plot(L, g, c=INK2, lw=1.2)
    a.axhline(2.0, ls="--", c=SERIES[2], label="teoria: m = 2")
    a.errorbar(L, m, yerr=[m - lo, hi - m], fmt="o", c=SERIES[0], ms=6, capsize=3, lw=1.5,
               label="m̂ z danych (CI 95%, bootstrap po spółkach)")
    a.set(xlabel="próg obsunięcia L [%]", ylabel="wykładnik m̂", title="(A) Wykładnik Basquina a próg zniszczenia")
    a.legend(fontsize=7.5, loc="upper left")

    xs = []
    for i, r in enumerate(res.rows):
        bt = r.fit.bins
        ok = np.isfinite(bt.km_median) & (bt.km_median > 0)
        xs.append(bt.km_median[ok] / r.episodes.D**2)
        bx.plot(xs[-1], 100 * bt.center[ok], "-o", ms=4, lw=1.5, c=SERIES[i % len(SERIES)], label=f"L = {r.L:.0%}")
    allx = np.concatenate(xs)
    xx = np.geomspace(allx.min() * 0.7, allx.max() * 1.4, 50)
    bx.plot(xx, 100 / np.sqrt(xx), ls="--", c=INK2, lw=1.2, label="wzorzec N/D² = σ⁻²")
    bx.set(xscale="log", yscale="log", xlabel="N / D²  (czas przeskalowany progiem)", ylabel="σ dzienna [%]",
           title="(B) Kolaps danych: test skalowania C = D²")
    _plain_log(bx)
    bx.legend(fontsize=7.5)
    return _save(fig, path)


def fig_backtest(backtests: list, main: int, path: Path, model: str = "MASZYNA") -> Path:
    from .prognoza import log_loss

    from matplotlib.ticker import MaxNLocator

    n = len(backtests)
    fig = plt.figure(figsize=(4.2 * n + 1.2, 8.4))
    gs = fig.add_gridspec(2, n * 2, height_ratios=[1, 1], hspace=0.5, wspace=0.35)
    first = None
    for i, bt in enumerate(backtests):
        ax = fig.add_subplot(gs[0, 2 * i : 2 * i + 2], sharey=first)
        first = first or ax
        sc = bt.scores()["skill_ll"].drop("klimatologia")
        names = list(sc.index)
        y = np.arange(len(names))[::-1]
        highlight = {model: SERIES[0], "logit σ": SERIES[1], "logit σ+VIX": SERIES[2]}
        colors = [highlight.get(m, MUTED) for m in names]
        ax.barh(y, 100 * sc.to_numpy(), color=colors, height=0.6)
        ax.axvline(0, c=INK2, lw=0.8)
        ax.set_yticks(y, names, fontsize=8)
        ax.tick_params(axis="y", labelleft=i == 0)
        for yy, v in zip(y, sc.to_numpy()):
            ax.annotate(f"{100 * v:+.1f}%", (100 * v, yy), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=7.5, color=INK2)
        ax.set(xlabel="skill log-loss vs klimatologia [%]",
               title=f"Obsunięcie ≥ {bt.L:.0%} w {bt.H} sesji\n(częstość {bt.y.mean():.0%}, n = {bt.y.size:,})".replace(",", " "))
        ax.grid(axis="y", visible=False)
        vals = 100 * sc.to_numpy()
        span = max(vals.max(), 0) - min(vals.min(), 0)
        ax.set_xlim(min(vals.min(), 0) - 0.3 * span, max(vals.max(), 0) + 0.3 * span)

    bt = backtests[main]
    ax = fig.add_subplot(gs[1, :n])
    for m, c in (("logit σ", SERIES[1]), (model, SERIES[0]), ("GBM (notatka)", MUTED)):
        if m not in bt.p:
            continue
        mp, my, cnt = bt.reliability(m)
        ax.plot(mp, my, "-o", c=c, ms=5, lw=1.6, label=m)
    ax.plot([0, 1], [0, 1], ls="--", c=INK2, lw=1)
    ax.set(xlabel="prognozowane p (decyle)", ylabel="obserwowana częstość", xlim=(0, 1), ylim=(0, 1),
           title=f"Kalibracja (obsunięcie ≥ {bt.L:.0%} w {bt.H} sesji)")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = fig.add_subplot(gs[1, n:])
    d = bt.by_year(model, "logit σ")
    ax.bar(d.index, 1000 * d.to_numpy(), color=[SERIES[0] if v > 0 else SERIES[1] for v in d.to_numpy()], width=0.7)
    ax.axhline(0, c=INK2, lw=0.8)
    ax.set(xlabel="rok", ylabel=f"Δ log-loss × 1000 (> 0: {model} lepszy)",
           title=f"{model} vs „logit σ” rok po roku (obsunięcie ≥ {bt.L:.0%} w {bt.H} sesji)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_field(field: LiquidityField, ll: LeadLag, path: Path, n_events: int = 5) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), gridspec_kw=dict(height_ratios=[1, 1.3, 1]))
    top, mid, bot = axes
    d = field.dates
    top.plot(d, 100 * field.spread, c=SERIES[0], lw=0.7, label=f"{field.estimator.upper()}, momenty w przekroju (ze znakiem)")
    neg = field.spread < 0
    top.scatter(d[neg], 100 * field.spread[neg], s=3, c=SERIES[1], zorder=3, label="m < 0 → półobrót fazy (nie przycinamy)")
    top.axhline(0, c=INK2, lw=0.6)
    for t in np.argsort(-np.abs(field.r))[:n_events]:
        top.axvline(d[t], c=MUTED, lw=0.6, ls=":")
    top.set(ylabel="moduł m: spread rynkowy [%]", title=r"Pole płynności $\psi = m\,e^{i\varphi}$")
    top.legend(fontsize=7.5, loc="upper left")

    cw = ll.scalogram
    pw = np.log10(cw.power() + 1e-300)
    lo, hi = np.nanpercentile(pw, [5, 99.5])
    mid.pcolormesh(d, cw.periods, pw, cmap=BLUES, vmin=lo, vmax=hi, shading="auto")
    mid.plot(d, np.minimum(cw.coi, cw.periods.max()), c=INK, ls="--", lw=1)
    mid.fill_between(d, np.minimum(cw.coi, cw.periods.max()), cw.periods.max(), color=SURFACE, alpha=0.55, lw=0)
    mid.set(yscale="log", ylabel="okres cyklu [sesje]", ylim=(cw.periods.max(), cw.periods.min()),
            title=r"Skalogram $|W_\psi|^2$ (log$_{10}$, korekta skali) — za łukiem przerywanym strefa brzegowa")
    _plain_log(mid, "y")
    mid.grid(False)

    pv = ll.vs_velocity
    sig = pv.significant
    bot.plot(pv.periods, pv.lag, c=MUTED, lw=1.2, marker="o", ms=4, label="nieistotne wobec surogatów")
    bot.scatter(pv.periods[sig], pv.lag[sig], s=48, c=SERIES[0], zorder=4, edgecolor=SURFACE, lw=1.5,
                label="istotne (R̄ > 95. perc. surogatów)")
    bot.axhline(0, c=INK2, lw=0.6)
    bot.set(xscale="log", xlabel="okres cyklu [sesje]", ylabel="lag [sesje] (+ = spread wyprzedza)",
            title="Opóźnienie fazowe spread ↔ prędkość ceny x według skali")
    _plain_log(bot, "x")
    bot.legend(fontsize=7.5)
    fig.tight_layout()
    return _save(fig, path)
