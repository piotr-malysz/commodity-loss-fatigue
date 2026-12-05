"""Extra forecasting benchmarks suggested by the literature, evaluated with the registered walk-forward machinery.

Outside the registered code (`search`, `forecast`, `robustness` are imported, never changed), so the code sums of
`results_phase_confirmation` still hold. Added candidates:

* GARCH(1,1) with Student-t innovations (ν = 6) and PER-STOCK parameters chosen causally on a wide persistence grid
  (α + β from 0.3). The registered `robustness.garch_forecast` is Gaussian, shares one (α, β) across stocks and
  keeps α + β ≥ 0.80; with earnings jumps the Gaussian likelihood pushes single-stock persistence down, the t
  likelihood does much less so.
* Idiosyncratic volatility and beta over 252 sessions against the equal-weight panel return — the two strongest
  predictors of the cross-section of maximum drawdown in Goldberg & Mouti (2022, J. Finance & Data Science 8,
  353–387), next to total volatility.
* Parameter-free theory: P(τ_D ≤ H) from the drawdown distribution (`theory.drawdown_cdf`) with the causal panel
  drift and the daily-monitoring correction, fed with σ₆₀ or with the GARCH-t mean volatility over H. No
  coefficients are fitted, so nothing can be learned from one regime and carried into the next.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import robustness, search
from .data import Panel, Segmentation
from .forecast import Backtest, Features, block_bootstrap_mean, log_loss, rolling_mean, verdict_of
from .theory import drawdown_cdf, drawdown_depth, effective_depth

Array = NDArray[np.float64]

_GA = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25])
_GP = np.array([0.30, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995])
GRID = np.array([(a, p) for a in _GA for p in _GP if p - a >= 0])


def garch_t_forecast(r: Array, H: int, *, nu: float = 6.0, refit: int = 252, start: int = 504,
                     min_obs: int = 500) -> Array:
    """Causal GARCH(1,1)-t forecast of the mean volatility over the next H sessions, parameters per stock.

    Variance target = mean r² since the start of the sample (as in `robustness.garch_forecast`). Every `refit`
    sessions each stock takes the (α, α+β) grid point with the highest t log-likelihood accumulated so far; stocks
    with fewer than `min_obs` observations take the point chosen most often across stocks.
    """
    T, K = r.shape
    ok = np.isfinite(r)
    r0 = np.where(ok, r, 0.0)
    cnt = np.cumsum(ok, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        target = np.cumsum(r0 * r0, axis=0) / np.maximum(cnt, 1)
    target = np.where(cnt >= 252, target, np.nan)
    A, P = GRID[:, 0][:, None], GRID[:, 1][:, None]
    B = P - A
    h = np.full((len(GRID), K), np.nan)
    ll = np.zeros((len(GRID), K))
    nobs = np.zeros(K)
    refits = set(range(start, T, refit))
    choice_at: dict[int, NDArray[np.int64]] = {}
    default = int(np.argmin((GRID[:, 0] - 0.07) ** 2 + (GRID[:, 1] - 0.98) ** 2))
    c = (nu + 1) / 2
    for t in range(1, T):
        tgt = target[t - 1]
        h = np.where(np.isnan(h) & np.isfinite(tgt), tgt, h)
        upd = np.isfinite(tgt) & ok[t - 1]
        h = np.where(upd, tgt * (1 - P) + A * r0[t - 1] ** 2 + B * h, h)
        m = ok[t] & np.isfinite(h[0])
        if m.any():
            hh = h[:, m]
            ll[:, m] += -0.5 * np.log(hh) - c * np.log1p(r0[t, m] ** 2 / (hh * (nu - 2)))
            nobs[m] += 1
        if t in refits:
            best = np.argmax(ll, axis=0)
            enough = nobs >= min_obs
            common = int(np.bincount(best[enough], minlength=len(GRID)).argmax()) if enough.any() else default
            choice_at[t] = np.where(enough, best, common)
    gi = np.full(K, default)
    hv = np.full(K, np.nan)
    out = np.full((T, K), np.nan)
    for t in range(1, T):
        if t in choice_at:
            gi = choice_at[t]
        a, p = GRID[gi, 0], GRID[gi, 1]
        b = p - a
        tgt = target[t - 1]
        hv = np.where(np.isnan(hv) & np.isfinite(tgt), tgt, hv)
        upd = np.isfinite(tgt) & ok[t - 1]
        hv = np.where(upd, tgt * (1 - p) + a * r0[t - 1] ** 2 + b * hv, hv)
        tgt_t = target[t]
        h_next = np.where(ok[t] & np.isfinite(tgt_t), tgt_t * (1 - p) + a * r0[t] ** 2 + b * hv, hv)
        avg = tgt_t + (h_next - tgt_t) * (1 - p**H) / (H * (1 - p))
        out[t] = np.sqrt(np.maximum(avg, 1e-12))
    return out


def idio_beta(r: Array, window: int = 252, min_count: int = 126) -> tuple[Array, Array]:
    """Rolling beta and idiosyncratic volatility against the equal-weight panel return (causal, day t included)."""
    ok = np.isfinite(r)
    n = ok.sum(axis=1)
    m = np.where(n > 0, np.where(ok, r, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
    M = np.where(ok, m[:, None], np.nan)
    Er, Em = rolling_mean(r, window, min_count), rolling_mean(M, window, min_count)
    Erm, Em2, Er2 = (rolling_mean(x, window, min_count) for x in (r * M, M * M, r * r))
    with np.errstate(invalid="ignore", divide="ignore"):
        var_m = Em2 - Em * Em
        beta = (Erm - Er * Em) / var_m
        idio = np.sqrt(np.maximum(Er2 - Er * Er - beta * beta * var_m, 1e-12))
    return beta, idio


SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "GARCH(1,1)": robustness.SPECS["GARCH(1,1)"],
    "HAR-RV with range": robustness.SPECS["HAR-RV with range"],
    "best simple volatility": robustness.SPECS["best simple volatility"],
    "GARCH-t per stock": ("logit", ("ln_sigma60", "ln_garcht_H")),
    "σ + idio vol + β": ("logit", ("ln_sigma60", "ln_idio_252", "beta_252")),
    "best + GARCH-t": ("logit", robustness.BEST + ("ln_garcht_H",)),
    "best + idio vol + β": ("logit", robustness.BEST + ("ln_idio_252", "beta_252")),
}
NO_FIT = ("theory(σ₆₀), no fit", "theory(GARCH-t), no fit")


@dataclass
class TaskResult:
    bt: Backtest
    garch_t_choice: pd.Series


def run_task(panel: Panel, segmentation: Segmentation, f: Features, bank, L: float, H: int) -> TaskResult:
    """One task (L, H): registered vol benchmarks + new columns, then the parameter-free theory forecasts."""
    sig_gt = garch_t_forecast(f.r, H)
    beta, idio = idio_beta(f.r)
    bank.cols.update(robustness.vol_columns(panel, segmentation, f, H))
    with np.errstate(divide="ignore", invalid="ignore"):
        bank.cols.update({"ln_garcht_H": np.log(sig_gt), "ln_idio_252": np.log(idio),
                          "beta_252": np.clip(beta, -1.0, 4.0)})
    bt = search.evaluate(f, bank, L, H, SPECS)
    D = float(drawdown_depth(L))
    mu = f.mu[bt.origin]
    for name, sig in zip(NO_FIT, (f.sigma60, sig_gt)):
        s = sig[bt.origin, bt.stock]
        s = np.where(np.isfinite(s), s, f.sigma60[bt.origin, bt.stock])
        bt.p[name] = np.clip(drawdown_cdf(H, s, effective_depth(D, s), mu), 1e-4, 1 - 1e-4)
    return TaskResult(bt, pd.Series(sig_gt[-1]).describe())


def run(panel: Panel, segmentation: Segmentation, f: Features, tasks=search.TASKS) -> list[TaskResult]:
    bank = search.build_bank(panel, segmentation, f)
    return [run_task(panel, segmentation, f, bank, L, H) for L, H in tasks]


def _cmp(bt: Backtest, model: str, against: str, year_blocks: bool = False) -> dict:
    """Δ log-loss (> 0 = `model` better) with the registered bootstrap over days; optionally ~1-year blocks."""
    if not year_blocks:
        return bt.compare(model, against)
    d = log_loss(bt.p[against], bt.y) - log_loss(bt.p[model], bt.y)
    per_day = pd.Series(d).groupby(bt.origin).mean().to_numpy()
    mean, ci, p = block_bootstrap_mean(per_day, 252 // bt.step)
    return dict(delta_ll=mean, ci95=ci, p_value=p, rel_gain=mean / log_loss(bt.p[against], bt.y).mean())


def format_report(sets: dict[str, list[TaskResult]]) -> str:
    short = {"BETTER": "better", "WORSE": "worse", "no significant difference": "tie"}
    models = list(SPECS) + list(NO_FIT)
    lines = ["EXTRA BENCHMARKS FROM THE LITERATURE — walk-forward, same rows, bootstrap over forecast days", ""]
    for label, res in sets.items():
        bts = [r.bt for r in res]
        lines += [f"=== Set: {label} ===", ""]
        for bt in bts:
            sc = bt.scores()
            lines.append(f"  L = {bt.L:.0%}, H = {bt.H}: {bt.y.size} forecasts, {np.unique(bt.origin).size} days, "
                         f"event frequency {bt.y.mean():.1%}")
            lines.append(f"    {'model':<28} {'log-loss':>9} {'skill LL':>9} {'skill Brier':>11} {'AUC':>6} {'mean p':>7}")
            for m in ("climatology", "logit σ") + tuple(models):
                r = sc.loc[m]
                lines.append(f"    {m:<28} {r.log_loss:>9.4f} {r.skill_ll:>+9.1%} {r.skill_brier:>+11.1%} "
                             f"{r.auc:>6.3f} {r.mean_p:>7.1%}")
            lines.append("")
        for against in ("logit σ", "best simple volatility"):
            lines.append(f"  Relative log-loss gain against “{against}” (CI95 by day, block H; [·] = ~1-year blocks):")
            lines.append(f"    {'model':<28}" + "".join(f"{'H = ' + str(bt.H):>30}" for bt in bts))
            for m in models:
                if m == against:
                    continue
                cells = []
                for bt in bts:
                    c, cy = _cmp(bt, m, against), _cmp(bt, m, against, year_blocks=True)
                    cells.append(f"{c['rel_gain']:+.2%} {short[verdict_of(c)]} [{short[verdict_of(cy)]}]")
                lines.append(f"    {m:<28}" + "".join(f"{x:>30}" for x in cells))
            lines.append("")
    return "\n".join(lines)


def to_frame(sets: dict[str, list[TaskResult]]) -> pd.DataFrame:
    rows = []
    for label, res in sets.items():
        for r in res:
            bt = r.bt
            sc = bt.scores()
            for m in sc.index:
                row = dict(set=label, L=bt.L, H=bt.H, model=m, **sc.loc[m].to_dict())
                for against in ("logit σ", "best simple volatility"):
                    if m != against and m in bt.p:
                        c = bt.compare(m, against)
                        row[f"gain_vs_{against}"] = c["rel_gain"]
                        row[f"ci_lo_vs_{against}"], row[f"ci_hi_vs_{against}"] = c["ci95"]
                rows.append(row)
    return pd.DataFrame(rows)
