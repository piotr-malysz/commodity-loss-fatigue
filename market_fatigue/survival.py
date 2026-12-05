"""Wöhler curve without the in-episode-σ identity: ex-ante σ, censored AFT, time-block bootstrap, drift test.

`wohler.fit_basquin` regresses ln N on the σ measured INSIDE the episode and keeps only completed episodes. Then
N·σ̂² ≈ Σr² is algebra and Σr²/D² ≈ 1 holds on average for any continuous martingale (Y² − ⟨X⟩ is a local
martingale for the drawdown Y), so m ≈ 2 − slope(ln Σr²/D² on ln σ) is close to 2 by construction, and σ bins built
from in-episode σ select on the outcome ("calm" episodes are long because nothing happened in them).

This module keeps the episode definition of `wohler` but
  * measures σ BEFORE the episode (`window` sessions, at least `min_obs`), starting episodes after a burn-in;
  * puts censored episodes into the likelihood (log-normal AFT, as for run-outs in ISO 12107);
  * cuts every episode into calendar-quarter pieces (counting-process form with left truncation, so the
    log-likelihood is exactly the full one) and bootstraps moving blocks of quarters SHARED by all stocks — episodes
    of different stocks overlap in time and react to the same shocks — optionally crossed with a stock bootstrap;
  * tests the theory directly instead of m = 2: ln N = ln median_theory(σ; μ, D) + a + b·ln(σ/σ*), where the
    median includes drift and the daily-monitoring correction (`theory`), H0: a = b = 0, separately below and above
    the knee σ* = √(2μD), plus the drift μ* at which b̂(μ) = 0;
  * runs the same procedure on two null panels: GBM with the same volatilities and a stationary block bootstrap of
    each segment's own returns (fat tails and short-range volatility clustering).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import Panel, Segmentation, SegmentStack, stack_segments
from .theory import TRADING_DAYS, drawdown_depth, drawdown_quantile, effective_depth, fatigue_limit
from .wohler import km_median, simulate_gbm_like

Array = NDArray[np.float64]
_LN2PI = 0.9189385332046727
SCHEMES = ("stock", "time", "both")


@dataclass(frozen=True)
class ExAnteEpisodes:
    """Episodes of every segment, started after `burn` sessions so that σ can be measured before each start."""
    segment: NDArray[np.int64]
    stock: NDArray[np.int64]
    start: NDArray[np.int64]
    duration: NDArray[np.int64]
    failed: NDArray[np.bool_]
    sigma_ex_ante: Array
    sigma_in: Array
    damage: Array
    L: float

    def __len__(self) -> int:
        return int(self.duration.size)

    @property
    def D(self) -> float:
        return float(drawdown_depth(self.L))


def extract_ex_ante(stack: SegmentStack, L: float, *, window: int = 250, min_obs: int = 60,
                    burn: int = 120) -> ExAnteEpisodes:
    """Successive episodes from row `burn` of each segment until a drawdown L (event) or the segment end (censoring)."""
    D = float(drawdown_depth(L))
    rows = {k: [] for k in ("segment", "start", "duration", "failed", "sig_ex", "sig_in", "rv")}
    for j in range(stack.logp.shape[1]):
        n = int(stack.length[j])
        if n < burn + 30:
            continue
        x = stack.logp[:n, j]
        r = np.diff(x)
        i0 = burn
        while i0 < n - 1:
            seg = x[i0:]
            hit = np.flatnonzero(np.maximum.accumulate(seg) - seg >= D)
            i1, failed = (i0 + int(hit[0]), True) if hit.size else (n - 1, False)
            past = r[max(0, i0 - window):i0]
            inside = r[i0:i1]
            rows["segment"].append(j)
            rows["start"].append(i0)
            rows["duration"].append(i1 - i0)
            rows["failed"].append(failed)
            rows["sig_ex"].append(past.std(ddof=1) if past.size >= min_obs else np.nan)
            rows["sig_in"].append(inside.std(ddof=1) if inside.size >= 3 else np.nan)
            rows["rv"].append(float(np.sum(inside * inside)))
            if not failed:
                break
            i0 = i1
    seg = np.array(rows["segment"], dtype=np.int64)
    return ExAnteEpisodes(
        segment=seg, stock=np.asarray(stack.ticker)[seg], start=np.array(rows["start"], dtype=np.int64),
        duration=np.array(rows["duration"], dtype=np.int64), failed=np.array(rows["failed"], dtype=bool),
        sigma_ex_ante=np.array(rows["sig_ex"]), sigma_in=np.array(rows["sig_in"]),
        damage=np.array(rows["rv"]) / D**2, L=L,
    )


@dataclass(frozen=True)
class Pieces:
    """Episode pieces (a, b] in time since the episode start, one per calendar quarter the episode is at risk in."""
    ep: NDArray[np.int64]
    a: Array
    b: Array
    event: NDArray[np.bool_]
    quarter: NDArray[np.int64]


def quarter_codes(dates: pd.DatetimeIndex) -> NDArray[np.int64]:
    """Consecutive integer code of the calendar quarter of each date."""
    d = pd.DatetimeIndex(dates)
    return np.asarray(d.year * 4 + d.quarter - 1, dtype=np.int64)


def make_pieces(eps: ExAnteEpisodes, stack: SegmentStack, quarter_of_row: NDArray[np.int64]) -> Pieces:
    """Cuts each episode at calendar-quarter boundaries; `quarter_of_row[t]` is the quarter of panel row t.

    The log-likelihood contribution of a piece is log f(b) or log S(b), minus log S(a); summed over the pieces of an
    episode it telescopes to the contribution of the whole episode.
    """
    if stack.start is None:
        raise ValueError("SegmentStack.start is needed to map episodes to calendar dates.")
    out = {k: [] for k in ("ep", "a", "b", "event", "quarter")}
    for k in range(len(eps)):
        row0 = int(stack.start[eps.segment[k]]) + int(eps.start[k])
        q = quarter_of_row[row0 + 1: row0 + int(eps.duration[k]) + 1]
        cut = np.flatnonzero(np.diff(q)) + 1
        s_, e_ = np.r_[0, cut], np.r_[cut, q.size]
        ev = np.zeros(s_.size, bool)
        ev[-1] = bool(eps.failed[k])
        out["ep"].append(np.full(s_.size, k)), out["a"].append(s_), out["b"].append(e_)
        out["event"].append(ev), out["quarter"].append(q[s_])
    cat = {k: np.concatenate(v) for k, v in out.items()}
    return Pieces(ep=cat["ep"].astype(np.int64), a=cat["a"].astype(float), b=cat["b"].astype(float),
                  event=cat["event"], quarter=cat["quarter"].astype(np.int64))


def whole_pieces(eps: ExAnteEpisodes) -> Pieces:
    """One piece per episode (no calendar split) — for panels without dates, e.g. null simulations."""
    n = len(eps)
    return Pieces(ep=np.arange(n), a=np.zeros(n), b=eps.duration.astype(float), event=eps.failed.copy(),
                  quarter=np.zeros(n, dtype=np.int64))


def fit_aft(P: Pieces, X: Array, ok: NDArray[np.bool_], offset: Array | None = None, w: Array | None = None,
            dist: str = "lognormal", x0: Array | None = None) -> tuple[Array, float]:
    """ML fit of ln N = offset + X·β + s·ε with ε ~ N(0, 1) (log-normal) or Gumbel-min (Weibull).

    Right censoring and left truncation come from the pieces; `w` are bootstrap weights of the pieces; `ok` selects
    episodes. Returns (β, ln s) and the negative log-likelihood. The gradient is analytic.
    """
    from scipy import optimize
    from scipy.special import log_ndtr

    keep = ok[P.ep] if w is None else ok[P.ep] & (w > 0)
    ep = P.ep[keep]
    Xp = X[ep]
    o = 0.0 if offset is None else offset[ep]
    lb = np.log(P.b[keep])
    av = P.a[keep]
    tr = av > 0
    la = np.log(np.where(tr, av, 1.0))
    ev = P.event[keep]
    evf = ev.astype(float)
    ww = np.ones(ep.size) if w is None else w[keep]
    p = X.shape[1]
    if x0 is None:
        whole = np.zeros(ok.size, bool)
        whole[np.unique(ep)] = True
        dur = np.zeros(ok.size)
        np.maximum.at(dur, P.ep, P.b)
        oe = 0.0 if offset is None else offset[whole]
        beta0 = np.linalg.lstsq(X[whole], np.log(dur[whole]) - oe, rcond=None)[0]
        x0 = np.r_[beta0, 0.3]

    def f(th: Array) -> tuple[float, Array]:
        ls = th[p]
        s = np.exp(ls)
        eta = o + Xp @ th[:p]
        zb, za = (lb - eta) / s, (la - eta) / s
        if dist == "lognormal":
            lsb = log_ndtr(-zb)
            lsa = np.where(tr, log_ndtr(-za), 0.0)
            lpb = -0.5 * zb * zb - _LN2PI
            ll = np.where(ev, lpb - ls, lsb) - lsa
            dzb = np.where(ev, -zb, -np.exp(lpb - lsb))
            dza = np.where(tr, np.exp(-0.5 * za * za - _LN2PI - lsa), 0.0)
        elif dist == "weibull":
            ezb = np.exp(np.clip(zb, -50, 50))
            eza = np.where(tr, np.exp(np.clip(za, -50, 50)), 0.0)
            ll = np.where(ev, zb - ezb - ls, -ezb) + eza
            dzb = np.where(ev, 1.0 - ezb, -ezb)
            dza = eza
        else:
            raise ValueError(dist)
        d_eta = -(dzb + dza) / s
        d_ls = -(dzb * zb + dza * np.where(tr, za, 0.0)) - evf
        return -float(np.sum(ww * ll)), -np.r_[Xp.T @ (ww * d_eta), np.sum(ww * d_ls)]

    res = optimize.minimize(f, x0, jac=True, method="L-BFGS-B")
    return res.x, float(res.fun)


def design(sigma: Array) -> tuple[Array, NDArray[np.bool_]]:
    """[1, ln σ] and the mask of usable σ."""
    ok = np.isfinite(sigma) & (sigma > 0.002) & (sigma < 0.15)
    return np.column_stack([np.ones(sigma.size), np.log(np.where(ok, sigma, 1.0))]), ok


SIGMA_GRID = np.geomspace(0.002, 0.15, 60)


def theory_log_median(mu: float, D: float, grid: Array = SIGMA_GRID):
    """ln of the theoretical median time to drawdown (drift μ, BGK daily monitoring) as an interpolant in ln σ."""
    med = drawdown_quantile(0.5, grid, effective_depth(D, grid), mu)
    vals = np.log(np.where(np.isfinite(med), med, 1e12))
    lg = np.log(grid)
    return lambda s: np.interp(np.log(np.asarray(s, dtype=float)), lg, vals)


def local_m(ln_med, sigma: float, h: float = 0.05) -> float:
    """Local Wöhler slope −d ln(median)/d ln σ of the theoretical curve."""
    return float(-(ln_med(sigma * np.exp(h)) - ln_med(sigma * np.exp(-h))) / (2 * h))


def mu_crossing(mus: Array, b: Array) -> float:
    """Drift at which b̂(μ) crosses zero (linear interpolation; clipped to the grid when it does not cross)."""
    o = np.argsort(mus)
    m_, b_ = np.asarray(mus)[o], np.asarray(b)[o]
    if not np.all(np.isfinite(b_)):
        return np.nan
    s = np.flatnonzero(np.sign(b_[:-1]) != np.sign(b_[1:]))
    if not s.size:
        return float(m_[0] if b_[0] > 0 else m_[-1])
    j = s[0]
    return float(m_[j] + (m_[j + 1] - m_[j]) * b_[j] / (b_[j] - b_[j + 1]))


def mbb_counts(nq: int, block: int, rng: np.random.Generator) -> Array:
    """How many times each of `nq` consecutive quarters is drawn by a circular moving-block bootstrap."""
    k = -(-nq // block)
    seq = ((rng.integers(0, nq, k)[:, None] + np.arange(block)[None, :]) % nq).ravel()[:nq]
    return np.bincount(seq, minlength=nq).astype(float)


def draw_weights(scheme: str, stock: NDArray[np.int64], quarter: NDArray[np.int64], n_stocks: int, q_lo: int,
                 nq: int, block: int, rng: np.random.Generator) -> Array:
    """Weight of each observation: (draws of its stock) × (draws of its quarter), by `scheme`."""
    w = np.ones(stock.size)
    if scheme in ("stock", "both"):
        w *= np.bincount(rng.integers(0, n_stocks, n_stocks), minlength=n_stocks)[stock]
    if scheme in ("time", "both"):
        w *= mbb_counts(nq, block, rng)[np.clip(quarter - q_lo, 0, nq - 1)]
    return w


def ci95(x: Array) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if x.size > 5 else (np.nan, np.nan)


def stationary_bootstrap_stack(stack: SegmentStack, block: float, rng: np.random.Generator) -> SegmentStack:
    """Each segment's own returns resampled by a stationary bootstrap (mean block `block`); same gaps and lengths."""
    r = stack.returns
    out = np.full_like(stack.logp, np.nan)
    for j in range(r.shape[1]):
        n = int(stack.length[j]) - 1
        x = r[:n, j]
        jump = rng.random(n) < 1.0 / block
        jump[0] = True
        bid = np.cumsum(jump) - 1
        starts = rng.integers(0, n, bid[-1] + 1)
        first = np.flatnonzero(jump)
        new = x[(starts[bid] + np.arange(n) - first[bid]) % n]
        out[: n + 1, j] = np.r_[0.0, np.cumsum(new)]
    return SegmentStack(out, stack.ticker, stack.length, stack.start)


MU_GRID_ANNUAL = (0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20)


@dataclass
class CheckResult:
    L: float
    mu: float
    sigma_star: float
    n_episodes: int
    n_failed: int
    n_pieces: int
    n_quarters: int
    n_stocks: int
    block: int
    v1_m: float
    identity_slope: float
    m: float
    m_weibull: float
    aic_weibull_minus_lognormal: float
    offset: dict[str, Array] = field(default_factory=dict)
    boot: dict[str, dict[str, Array]] = field(default_factory=dict)
    mu_grid: Array = field(default_factory=lambda: np.array([]))
    b_profile: Array = field(default_factory=lambda: np.array([]))
    mu_star: float = np.nan
    km_table: pd.DataFrame | None = None
    km_table_in: pd.DataFrame | None = None
    null: dict[str, dict[str, Array]] = field(default_factory=dict)
    local_m: dict[float, float] = field(default_factory=dict)


def _km_ratio_table(N: NDArray, failed: NDArray, sigma: Array, ln_med, n_bins: int = 10) -> pd.DataFrame:
    """Kaplan–Meier median / theoretical median in σ deciles."""
    ok = np.isfinite(sigma) & (sigma > 0)
    s, n_, f_ = sigma[ok], N[ok], failed[ok]
    edges = np.unique(np.quantile(np.log(s), np.linspace(0, 1, n_bins + 1)))
    k = np.clip(np.searchsorted(edges, np.log(s), side="right") - 1, 0, edges.size - 2)
    rows = []
    for j in range(edges.size - 1):
        m = k == j
        c = float(np.exp(np.median(np.log(s[m]))))
        km = km_median(n_[m], f_[m])
        th = float(np.exp(ln_med(c)))
        rows.append(dict(sigma=c, n=int(m.sum()), censored=float(1 - f_[m].mean()), km_median=km,
                         theory_median=th, ratio=km / th))
    return pd.DataFrame(rows)


def _null_stats(stack: SegmentStack, L: float, ln_meds: dict[float, object], mu: float, sigma_star: float,
                **ep_kw) -> dict[str, float]:
    eps = extract_ex_ante(stack, L, **ep_kw)
    P = whole_pieces(eps)
    X, ok = design(eps.sigma_ex_ante)
    th, _ = fit_aft(P, X, ok)
    lnk = np.log(np.where(ok, eps.sigma_ex_ante, sigma_star) / sigma_star)
    Xo = np.column_stack([np.ones(len(eps)), lnk])
    Xr = np.column_stack([np.ones(len(eps)), np.minimum(lnk, 0), np.maximum(lnk, 0)])
    s_safe = np.where(ok, eps.sigma_ex_ante, sigma_star)
    o_mu = ln_meds[mu](s_safe)
    t1, _ = fit_aft(P, Xo, ok, o_mu)
    t2, _ = fit_aft(P, Xr, ok, o_mu)
    b_prof = [fit_aft(P, Xo, ok, ln_meds[m_](s_safe))[0][1] for m_ in sorted(ln_meds)]
    return dict(m=-th[1], a=t1[0], b=t1[1], b_lo=t2[1], b_hi=t2[2],
                mu_star=mu_crossing(np.array(sorted(ln_meds)) * TRADING_DAYS, np.array(b_prof)))


def analyze(
    panel: Panel, segmentation: Segmentation, L: float = 0.20, *, window: int = 250, min_obs: int = 60,
    burn: int = 120, n_boot: int = 300, block: int = 2, n_null: int = 10, null_block: float = 50.0,
    seed: int = 0, log=print,
) -> CheckResult:
    """Full check of the Wöhler curve at threshold L (see the module docstring)."""
    rng = np.random.default_rng(seed)
    stack = stack_segments(panel, segmentation)
    mu = stack.daily_drift()
    D = float(drawdown_depth(L))
    s_star = fatigue_limit(mu, D) or 0.01
    ep_kw = dict(window=window, min_obs=min_obs, burn=burn)
    eps = extract_ex_ante(stack, L, **ep_kw)
    qrow = quarter_codes(panel.dates)
    P = make_pieces(eps, stack, qrow)
    q_lo, nq = int(P.quarter.min()), int(P.quarter.max() - P.quarter.min() + 1)
    n_st = int(panel.shape[1])
    stock_p = eps.stock[P.ep]
    log(f"  {len(eps)} episodes ({int(eps.failed.sum())} failures), {P.ep.size} quarter pieces in {nq} quarters")

    s_in, N = eps.sigma_in, eps.duration
    u = eps.failed & (N >= 10) & np.isfinite(s_in) & (s_in > 0)
    v1_m = float(-np.polyfit(np.log(s_in[u]), np.log(N[u]), 1)[0])
    ident = float(np.polyfit(np.log(s_in[u]), np.log(eps.damage[u]), 1)[0])

    X, ok = design(eps.sigma_ex_ante)
    th_m, nll_ln = fit_aft(P, X, ok)
    th_w, nll_wb = fit_aft(P, X, ok, dist="weibull")

    mus = sorted(set(np.array(MU_GRID_ANNUAL) / TRADING_DAYS) | {0.0, mu})
    ln_meds = {m_: theory_log_median(m_, D) for m_ in mus}
    s_safe = np.where(ok, eps.sigma_ex_ante, s_star)
    lnk = np.log(s_safe / s_star)
    Xo = np.column_stack([np.ones(len(eps)), lnk])
    Xr = np.column_stack([np.ones(len(eps)), np.minimum(lnk, 0), np.maximum(lnk, 0)])
    OFF = {m_: ln_meds[m_](s_safe) for m_ in mus}
    specs = {"O_mu": (Xo, OFF[mu]), "O_0": (Xo, OFF[0.0]), "O_regimes": (Xr, OFF[mu])}
    offset = {k: fit_aft(P, Xs, ok, o)[0] for k, (Xs, o) in specs.items()}
    prof0 = {m_: fit_aft(P, Xo, ok, OFF[m_])[0] for m_ in mus}
    b_prof = np.array([prof0[m_][1] for m_ in mus])

    res = CheckResult(
        L=L, mu=mu, sigma_star=s_star, n_episodes=len(eps), n_failed=int(eps.failed.sum()), n_pieces=int(P.ep.size),
        n_quarters=nq, n_stocks=int(np.unique(eps.stock).size), block=block, v1_m=v1_m, identity_slope=ident,
        m=float(-th_m[1]), m_weibull=float(-th_w[1]), aic_weibull_minus_lognormal=2 * (nll_wb - nll_ln),
        offset=offset, mu_grid=np.array(mus) * TRADING_DAYS, b_profile=b_prof,
        mu_star=mu_crossing(np.array(mus) * TRADING_DAYS, b_prof),
        km_table=_km_ratio_table(N, eps.failed, eps.sigma_ex_ante, ln_meds[mu]),
        local_m={s: local_m(ln_meds[mu], s) for s in (0.008, 0.010, s_star, 0.02, 0.03, 0.045)},
    )
    res.km_table_in = _km_ratio_table(N, eps.failed, s_in, ln_meds[mu])

    for scheme in SCHEMES:
        b = {k: [] for k in ("m", "O_mu", "O_0", "O_regimes", "mu_star")}
        for _ in range(n_boot):
            w = draw_weights(scheme, stock_p, P.quarter, n_st, q_lo, nq, block, rng)
            b["m"].append(-fit_aft(P, X, ok, None, w, x0=th_m)[0][1])
            for k, (Xs, o) in specs.items():
                b[k].append(fit_aft(P, Xs, ok, o, w, x0=offset[k])[0])
            if scheme == "both":
                bp = [fit_aft(P, Xo, ok, OFF[m_], w, x0=prof0[m_])[0][1] for m_ in mus]
                b["mu_star"].append(mu_crossing(np.array(mus) * TRADING_DAYS, np.array(bp)))
        res.boot[scheme] = {k: np.array(v) for k, v in b.items() if len(v)}
        log(f"  bootstrap {scheme}: m CI {ci95(res.boot[scheme]['m'])}, b CI {ci95(res.boot[scheme]['O_mu'][:, 1])}")

    for kind in ("gbm", "block bootstrap"):
        reps = []
        for _ in range(n_null):
            sim = (simulate_gbm_like(stack, mu, rng) if kind == "gbm"
                   else stationary_bootstrap_stack(stack, null_block, rng))
            reps.append(_null_stats(sim, L, ln_meds, mu, s_star, **ep_kw))
        res.null[kind] = {k: np.array([r[k] for r in reps]) for k in reps[0]}
        log(f"  null {kind}: m {np.nanmean(res.null[kind]['m']):.3f}, b {np.nanmean(res.null[kind]['b']):+.3f}")
    return res


def format_report(res: CheckResult) -> str:
    def fci(x):
        lo, hi = ci95(x)
        return f"[{lo:.3f}; {hi:.3f}]"

    def nul(k):
        return "  ".join(f"{name}: {np.nanmean(v[k]):+.3f} ± {np.nanstd(v[k]):.3f}" for name, v in res.null.items())

    L = res.L
    lines = [
        f"WÖHLER CURVE CHECK — ex-ante σ, censored AFT, time-block bootstrap, test against the drift curve (L = {L:.0%})",
        f"  {res.n_episodes} episodes ({res.n_failed} failures), {res.n_stocks} stocks, {res.n_pieces} quarter pieces "
        f"in {res.n_quarters} quarters; panel drift μ̂ = {res.mu * TRADING_DAYS:.1%}/yr, knee σ* = {res.sigma_star:.2%}/day",
        "",
        "1. Why the published m̂ ≈ 2 is (almost) an identity",
        f"   OLS on in-episode σ, completed episodes with N ≥ 10 (as in `wohler`): m̂ = {res.v1_m:.3f}",
        f"   slope of ln(Σr²/D²) on ln σ_in = {res.identity_slope:+.3f}  →  2 − slope = {2 - res.identity_slope:.3f}",
        "",
        f"2. Exponent with σ measured BEFORE the episode (censored log-normal AFT; CI: blocks of {res.block} quarters)",
        f"   m̂ = {res.m:.3f}   by stocks {fci(res.boot['stock']['m'])}   by quarters {fci(res.boot['time']['m'])}   "
        f"stocks × quarters {fci(res.boot['both']['m'])}",
        f"   Weibull AFT: m̂ = {res.m_weibull:.3f};  AIC(Weibull) − AIC(log-normal) = {res.aic_weibull_minus_lognormal:+.1f}",
        f"   same procedure on null panels: {nul('m')}",
        "",
        "3. Test against the theoretical curve: ln N = ln median_theory(σ; μ, D) + a + b·ln(σ/σ*)",
        "   local slope of the theory with drift: " + ", ".join(f"σ={s:.2%}: {m:.2f}" for s, m in res.local_m.items()),
    ]
    for key, lab in (("O_mu", f"μ = μ̂ ({res.mu * TRADING_DAYS:.1%})"), ("O_0", "μ = 0")):
        th = res.offset[key]
        lines.append(f"   {lab:<15} a = {th[0]:+.3f} (×{np.exp(th[0]):.2f} median)  b = {th[1]:+.3f}")
        for s in SCHEMES:
            B = res.boot[s][key]
            lines.append(f"      {s:<6}: a {fci(B[:, 0])}   b {fci(B[:, 1])}")
    th = res.offset["O_regimes"]
    B = res.boot["both"]["O_regimes"]
    lines += [
        f"   regimes (μ̂): b below σ* = {th[1]:+.3f} {fci(B[:, 1])}, b above σ* = {th[2]:+.3f} {fci(B[:, 2])} (stocks × quarters)",
        f"   null panels, b: {nul('b')}",
        f"   null panels, b below σ*: {nul('b_lo')};  above σ*: {nul('b_hi')}",
        "   profile b̂(μ): " + ", ".join(f"{m_:.1%}: {b:+.2f}" for m_, b in zip(res.mu_grid, res.b_profile)),
        f"   drift at which the shape matches (b̂ = 0): μ* = {res.mu_star:.1%}  CI {fci(res.boot['both']['mu_star'])}",
        f"   same procedure on null panels (true drift {res.mu * TRADING_DAYS:.1%}): {nul('mu_star')}",
        "",
        "4. Kaplan–Meier median / theoretical median (drift μ̂, daily monitoring) in σ deciles",
        f"   {'σ ex-ante':>10} {'n':>5} {'cens.':>6} {'KM/theory':>10}    |  {'σ in-episode':>12} {'KM/theory':>10}  (the `wohler` binning)",
    ]
    for (_, a), (_, b) in zip(res.km_table.iterrows(), res.km_table_in.iterrows()):
        lines.append(f"   {a.sigma:>10.2%} {int(a.n):>5d} {a.censored:>6.1%} {a.ratio:>10.2f}    |  {b.sigma:>12.2%} {b.ratio:>10.2f}")
    lines += ["   Binning by in-episode σ selects on the outcome; only the ex-ante column is a test of the material.", ""]
    return "\n".join(lines)


def to_json(res: CheckResult) -> dict:
    return dict(
        L=res.L, mu_annual=res.mu * TRADING_DAYS, sigma_star=res.sigma_star, episodes=res.n_episodes,
        failures=res.n_failed, quarters=res.n_quarters, block_quarters=res.block, v1_m=res.v1_m,
        identity_slope=res.identity_slope, m=res.m, m_ci={s: ci95(res.boot[s]["m"]) for s in SCHEMES},
        m_weibull=res.m_weibull, aic_weibull_minus_lognormal=res.aic_weibull_minus_lognormal,
        offset={k: v.tolist() for k, v in res.offset.items()},
        b_ci={s: ci95(res.boot[s]["O_mu"][:, 1]) for s in SCHEMES},
        a_ci={s: ci95(res.boot[s]["O_mu"][:, 0]) for s in SCHEMES},
        mu_star=res.mu_star, mu_star_ci=ci95(res.boot["both"]["mu_star"]),
        b_profile=dict(zip(map(float, res.mu_grid), map(float, res.b_profile))),
        null={k: {kk: [float(np.nanmean(vv)), float(np.nanstd(vv))] for kk, vv in v.items()} for k, v in res.null.items()},
    )


def fig_check(res: CheckResult, path) -> object:
    """Left: KM/theory ratio in σ deciles, ex-ante σ vs in-episode σ. Right: m̂ by method with intervals."""
    from pathlib import Path

    from . import plots

    plt = plots.plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for tab, col, mk, lab in ((res.km_table, plots.SERIES[0], "o", "σ measured before the episode"),
                              (res.km_table_in, plots.MUTED, "s", "σ measured inside the episode (`wohler`)")):
        a1.plot(100 * tab.sigma, tab.ratio, "-", marker=mk, color=col, ms=6, mec=plots.SURFACE, label=lab)
    a1.axhline(1.0, color=plots.INK, lw=1, ls="--", label="theory: drift μ̂ + daily monitoring")
    a1.axvline(100 * res.sigma_star, color=plots.SERIES[1], lw=0.8)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    a1.set_xscale("log")
    a1.set_yscale("log")
    for axis, ticks in ((a1.xaxis, [1, 1.5, 2, 3, 5, 8]), (a1.yaxis, [0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 1.75, 2])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    a1.set_xlabel("σ [%/day], deciles")
    a1.set_ylabel("Kaplan–Meier median / theoretical median")
    a1.set_title(f"A. Life relative to the theory (L = {res.L:.0%})")
    a1.legend(fontsize=8)

    rows = [("in-episode σ, OLS (published)", res.v1_m, None, None, plots.MUTED)]
    rows.append(("ex-ante σ, censored AFT", res.m, ci95(res.boot["stock"]["m"]), ci95(res.boot["both"]["m"]),
                 plots.SERIES[0]))
    for name, col in (("gbm", plots.INK2), ("block bootstrap", plots.SERIES[1])):
        v = res.null[name]["m"]
        mu_, sd_ = float(np.nanmean(v)), float(np.nanstd(v))
        rows.append((f"null: {name} (ex-ante, AFT)", mu_, (mu_ - 2 * sd_, mu_ + 2 * sd_), None, col))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, m, ci_in, ci_out, col) in zip(y, rows):
        if ci_out is not None:
            a2.plot(ci_out, [yy, yy], color=col, lw=1.4, alpha=0.5)
        if ci_in is not None:
            a2.plot(ci_in, [yy, yy], color=col, lw=4, solid_capstyle="round")
        a2.scatter([m], [yy], s=55, color=col, edgecolor=plots.SURFACE, zorder=5)
    a2.axvline(2.0, color=plots.INK, lw=1, ls="--")
    a2.set_yticks(y, [r[0] for r in rows])
    a2.set_xlabel("Basquin exponent m̂ (thick: CI by stocks; thin: stocks × quarters; nulls: ±2 sd)")
    a2.set_title("B. Exponent by method")
    fig.tight_layout()
    return plots._save(fig, Path(path))
