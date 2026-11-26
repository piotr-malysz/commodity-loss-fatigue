"""Market Wöhler curve: episode life until a drawdown L as a function of volatility σ.

An episode starts at the beginning of a segment or after the previous drawdown and ends with a drawdown (event) or
at the end of the segment (censoring). The slope m from the fit N = C·σ^{−m} is compared with a GBM with the same
volatilities; Kaplan–Meier medians in σ bins are compared with the theoretical median.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .data import SegmentStack
from .theory import TRADING_DAYS, drawdown_depth, drawdown_quantile, effective_depth, fatigue_limit


@dataclass(frozen=True)
class Episodes:
    """Drawdown episodes: stock, segment, start, length, whether ended by a drawdown, in-episode σ and ex-ante σ."""
    ticker: NDArray[np.int64]
    segment: NDArray[np.int64]
    start: NDArray[np.int64]
    duration: NDArray[np.int64]
    failed: NDArray[np.bool_]
    sigma: NDArray[np.float64]
    sigma_ex_ante: NDArray[np.float64]
    L: float

    def __len__(self) -> int:
        return int(self.duration.size)

    @property
    def D(self) -> float:
        return float(drawdown_depth(self.L))

    @property
    def censored_fraction(self) -> float:
        return float(1.0 - self.failed.mean()) if len(self) else np.nan

    def take(self, idx: NDArray) -> "Episodes":
        arrays = {f.name: getattr(self, f.name)[idx] for f in fields(self) if f.name != "L"}
        return Episodes(**arrays, L=self.L)


def extract_episodes(stack: SegmentStack, L: float, ex_ante_window: int = 60) -> Episodes:
    """Finds episodes up to successive drawdowns of L; ex-ante σ is computed from `ex_ante_window` sessions before the start."""
    D = float(drawdown_depth(L))
    logp = stack.logp
    T, S = logp.shape
    last = stack.length - 1
    r = stack.returns
    r0 = np.nan_to_num(r)
    c1 = np.vstack([np.zeros(S), np.cumsum(r0, axis=0)])
    c2 = np.vstack([np.zeros(S), np.cumsum(r0 * r0, axis=0)])

    peak = logp[0].copy()
    start = np.zeros(S, dtype=np.int64)
    rec_seg, rec_start, rec_end, rec_fail = [], [], [], []
    for t in range(1, T):
        alive = t <= last
        if not alive.any():
            break
        p = logp[t]
        np.fmax(peak, np.where(alive, p, -np.inf), out=peak)
        with np.errstate(invalid="ignore"):
            fail = alive & (peak - p >= D)
        if fail.any():
            idx = np.flatnonzero(fail)
            rec_seg.append(idx), rec_start.append(start[idx].copy())
            rec_end.append(np.full(idx.size, t)), rec_fail.append(np.ones(idx.size, bool))
            start[idx] = t
            peak[idx] = p[idx]
    idx = np.flatnonzero(last > start)
    rec_seg.append(idx), rec_start.append(start[idx]), rec_end.append(last[idx])
    rec_fail.append(np.zeros(idx.size, bool))

    seg = np.concatenate(rec_seg)
    a = np.concatenate(rec_start)
    b = np.concatenate(rec_end)
    n = b - a
    s1 = c1[b, seg] - c1[a, seg]
    s2 = c2[b, seg] - c2[a, seg]
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma = np.sqrt(np.maximum(s2 - s1 * s1 / n, 0.0) / (n - 1))
        w = ex_ante_window
        lo = a - w
        ok = lo >= 0
        lo = np.maximum(lo, 0)
        e1 = c1[a, seg] - c1[lo, seg]
        e2 = c2[a, seg] - c2[lo, seg]
        sig_ex = np.where(ok, np.sqrt(np.maximum(e2 - e1 * e1 / w, 0.0) / (w - 1)), np.nan)
    sigma = np.where(n >= 2, sigma, np.nan)
    order = np.lexsort((a, seg))
    return Episodes(
        ticker=stack.ticker[seg][order], segment=seg[order], start=a[order], duration=n[order],
        failed=np.concatenate(rec_fail)[order], sigma=sigma[order], sigma_ex_ante=sig_ex[order], L=L,
    )


def kaplan_meier(times: NDArray, events: NDArray) -> tuple[NDArray, NDArray]:
    """Kaplan–Meier estimator of the survival function (unique times, S(t))."""
    times = np.asarray(times)
    events = np.asarray(events, dtype=float)
    if times.size == 0:
        return np.array([]), np.array([])
    order = np.argsort(times, kind="stable")
    t, e = times[order], events[order]
    uniq, first = np.unique(t, return_index=True)
    deaths = np.add.reduceat(e, first)
    at_risk = t.size - first
    return uniq, np.cumprod(1.0 - deaths / at_risk)


def km_median(times: NDArray, events: NDArray) -> float:
    """Median from the Kaplan–Meier estimator (NaN when S does not fall to 0.5)."""
    u, S = kaplan_meier(times, events)
    hit = np.flatnonzero(S <= 0.5)
    return float(u[hit[0]]) if hit.size else np.nan


@dataclass(frozen=True)
class BinTable:
    edges: NDArray[np.float64]
    center: NDArray[np.float64]
    count: NDArray[np.int64]
    censored: NDArray[np.float64]
    km_median: NDArray[np.float64]
    used: NDArray[np.bool_]


@dataclass(frozen=True)
class BasquinFit:
    """Basquin fit: exponent m, ln C, number of episodes used, σ range and the bin table."""
    m: float
    log_c: float
    n_used: int
    sigma_range: tuple[float, float]
    bins: BinTable

    def life(self, sigma: NDArray) -> NDArray:
        return np.exp(self.log_c) * np.asarray(sigma) ** (-self.m)


def _bin_index(log_s: NDArray, edges: NDArray) -> NDArray[np.int64]:
    return np.clip(np.searchsorted(edges, log_s, side="right") - 1, 0, edges.size - 2)


def fit_basquin(
    eps: Episodes, *, n_bins: int = 10, min_life: int = 10, max_censored: float = 0.25,
    ex_ante: bool = False, with_km: bool = True,
) -> BasquinFit:
    """Fits ln N = ln C − m·ln σ on completed episodes.

    Only σ bins with censoring below `max_censored` and episodes longer than `min_life` sessions are used —
    so that censoring and very short episodes do not flatten the curve.
    """
    s = eps.sigma_ex_ante if ex_ante else eps.sigma
    ok = np.isfinite(s) & (s > 0)
    s, N, f = s[ok], eps.duration[ok], eps.failed[ok]
    nan_fit = BasquinFit(np.nan, np.nan, 0, (np.nan, np.nan),
                         BinTable(*(np.array([]) for _ in range(6))))
    if s.size < n_bins * 3:
        return nan_fit
    ls = np.log(s)
    edges = np.unique(np.quantile(ls, np.linspace(0.0, 1.0, n_bins + 1)))
    k = _bin_index(ls, edges)
    nb = edges.size - 1
    count = np.bincount(k, minlength=nb)
    cens = 1.0 - np.bincount(k, weights=f, minlength=nb) / np.maximum(count, 1)
    used = cens < max_censored
    if with_km:
        km = np.array([km_median(N[k == j], f[k == j]) for j in range(nb)])
        center = np.exp([np.median(ls[k == j]) if count[j] else np.nan for j in range(nb)])
    else:
        km = np.full(nb, np.nan)
        center = np.exp(0.5 * (edges[:-1] + edges[1:]))
    table = BinTable(np.exp(edges), center, count, cens, km, used)

    sel = f & (N >= min_life) & used[k]
    if sel.sum() < 3:
        return BasquinFit(np.nan, np.nan, int(sel.sum()), (np.nan, np.nan), table)
    x, y = ls[sel], np.log(N[sel])
    slope, intercept = np.polyfit(x, y, 1)
    return BasquinFit(float(-slope), float(intercept), int(sel.sum()),
                      (float(np.exp(x.min())), float(np.exp(x.max()))), table)


def bootstrap_m(
    eps: Episodes, n_boot: int = 400, seed: int = 0, level: float = 0.95, **fit_kw,
) -> tuple[float, float, NDArray[np.float64]]:
    """Interval for m from a stock bootstrap (whole stocks are resampled, not episodes)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(eps.ticker, kind="stable")
    _, first, counts = np.unique(eps.ticker[order], return_index=True, return_counts=True)
    groups = np.split(order, first[1:])
    ms = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        ms[b] = fit_basquin(eps.take(np.concatenate([groups[i] for i in pick])), with_km=False, **fit_kw).m
    a = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(ms, [a, 1.0 - a])
    return float(lo), float(hi), ms


def simulate_gbm_like(stack: SegmentStack, mu: float, rng: np.random.Generator) -> SegmentStack:
    """GBM simulation with each segment's volatility and a common drift, with the same pattern of gaps."""
    r = stack.returns
    sig = np.nanstd(r, axis=0, ddof=1)
    sim = mu + sig * rng.standard_normal(r.shape)
    logp = np.vstack([np.zeros(r.shape[1]), np.cumsum(sim, axis=0)])
    logp[np.isnan(stack.logp)] = np.nan
    return SegmentStack(logp, stack.ticker, stack.length, stack.start)


def benchmark_gbm(
    stack: SegmentStack, L: float, mu: float, reps: int = 20, seed: int = 1, **fit_kw,
) -> NDArray[np.float64]:
    """Distribution of m under the GBM hypothesis: `reps` runs of `simulate_gbm_like` and refitting."""
    rng = np.random.default_rng(seed)
    return np.array([
        fit_basquin(extract_episodes(simulate_gbm_like(stack, mu, rng), L), with_km=False, **fit_kw).m
        for _ in range(reps)
    ])


@dataclass
class ThresholdResult:
    L: float
    m: float
    ci: tuple[float, float]
    m_gbm: NDArray[np.float64]
    episodes: Episodes
    fit: BasquinFit

    @property
    def n_failures(self) -> int:
        return int(self.episodes.failed.sum())


@dataclass
class WohlerResult:
    mu: float
    main_L: float
    rows: list[ThresholdResult] = field(default_factory=list)
    ex_ante: BasquinFit | None = None
    ex_ante_ci: tuple[float, float] = (np.nan, np.nan)

    @property
    def main(self) -> ThresholdResult:
        return min(self.rows, key=lambda r: abs(r.L - self.main_L))

    @property
    def sigma_star(self) -> float:
        return fatigue_limit(self.mu, float(drawdown_depth(self.main_L)))


def analyze(
    stack: SegmentStack,
    Ls: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.30),
    main_L: float = 0.20,
    *,
    n_boot: int = 400,
    gbm_reps: int = 20,
    seed: int = 0,
    ex_ante_window: int = 60,
    n_bins: int = 10,
    min_life: int = 10,
    max_censored: float = 0.25,
) -> WohlerResult:
    """Full analysis: L threshold scan, fits, bootstrap, GBM benchmark and theoretical medians."""
    fit_kw = dict(n_bins=n_bins, min_life=min_life, max_censored=max_censored)
    Ls = sorted(set(Ls) | {main_L})
    res = WohlerResult(mu=stack.daily_drift(), main_L=main_L)
    for i, L in enumerate(Ls):
        eps = extract_episodes(stack, L, ex_ante_window)
        fit = fit_basquin(eps, **fit_kw)
        lo, hi, _ = bootstrap_m(eps, n_boot, seed=seed + i, **fit_kw) if n_boot else (np.nan, np.nan, None)
        m_gbm = benchmark_gbm(stack, L, res.mu, gbm_reps, seed=seed + 100 + i, **fit_kw) if gbm_reps else np.array([])
        res.rows.append(ThresholdResult(L, fit.m, (lo, hi), m_gbm, eps, fit))
        if np.isclose(L, main_L):
            res.ex_ante = fit_basquin(eps, ex_ante=True, **fit_kw)
            if n_boot:
                lo, hi, _ = bootstrap_m(eps, n_boot, seed=seed + 50, ex_ante=True, **fit_kw)
                res.ex_ante_ci = (lo, hi)
    return res


def format_report(res: WohlerResult) -> str:
    main = res.main
    eps = main.episodes
    D = eps.D
    sig = res.sigma_star
    lines = [
        "MARKET WÖHLER CURVE",
        f"  panel drift μ̂ = {res.mu * TRADING_DAYS:.1%} per year (log)",
        f"  L = {main.L:.0%}: {len(eps)} episodes, {main.n_failures} failures, censored {eps.censored_fraction:.1%}",
        f"  m̂ = {main.m:.3f}  CI95 [{main.ci[0]:.3f}; {main.ci[1]:.3f}]   (theory: m = 2, C = D² = {D * D:.4f})",
    ]
    if main.m_gbm.size:
        lines.append(f"  GBM benchmark (same procedure): {np.nanmean(main.m_gbm):.3f} ± {np.nanstd(main.m_gbm):.3f}")
    lines.append(f"  fatigue limit σ* = √(2μD) = {sig:.2%}/day ({sig * np.sqrt(TRADING_DAYS):.1%} per year)")
    if res.ex_ante is not None:
        lo, hi = res.ex_ante_ci
        lines.append(f"  ex-ante variant (σ from 60 sessions before the episode): m̂ = {res.ex_ante.m:.3f}"
                     + (f"  CI95 [{lo:.3f}; {hi:.3f}]" if np.isfinite(lo) else ""))
    lines += ["", "  Ductile–brittle transition (table 2):",
              f"  {'L':>5} {'m̂ (data)':>10} {'CI 95%':>18} {'m̂ (GBM)':>16} {'excess':>9} {'failures':>8}"]
    for r in res.rows:
        g = f"{np.nanmean(r.m_gbm):.3f} ± {np.nanstd(r.m_gbm):.3f}" if r.m_gbm.size else "—"
        ex = f"{r.m - np.nanmean(r.m_gbm):+.3f}" if r.m_gbm.size else "—"
        lines.append(f"  {r.L:>5.0%} {r.m:>10.3f} {f'[{r.ci[0]:.3f}; {r.ci[1]:.3f}]':>18} {g:>16} {ex:>9} {r.n_failures:>8}")
    b = main.fit.bins
    med = theory_median(b.center, D, res.mu)
    lines += ["", f"  Kaplan–Meier medians (L = {main.L:.0%}) vs theory:",
              f"  {'σ [%/day]':>9} {'n':>5} {'censored':>8} {'N_KM':>7} {'D²/σ²':>7} {'theory median':>15} {'KM/theory':>10}"]
    for c, n, ce, km, u, md in zip(b.center, b.count, b.censored, b.km_median, b.used, med):
        lines.append(f"  {c:>9.2%} {n:>5d} {ce:>8.1%} {km:>7.0f} {D * D / c**2:>7.0f} {md:>15.0f} {km / md:>10.2f}"
                     + ("" if u else "   (outside regression)"))
    lines += ["  D²/σ² is the driftless MEAN; the theory median (with drift and the daily-monitoring correction)",
              "  is directly comparable with the KM median. KM/theory > 1: material tougher than a diffusion."]
    return "\n".join(lines)


def theory_median(sigma: NDArray, D: float, mu: float) -> NDArray:
    """Theoretical median time to drawdown (with the BGK correction) for given σ."""
    sigma = np.asarray(sigma, dtype=float)
    return drawdown_quantile(0.5, sigma, effective_depth(D, sigma), mu)
