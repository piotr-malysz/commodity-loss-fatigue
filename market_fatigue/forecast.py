"""Walk-forward drawdown-risk forecasting and its evaluation.

Task: for each stock and forecast day t (every `step` sessions), the probability that within H sessions the price
falls by L from its running maximum. Models are logits on features known at t; refitting every `refit` sessions
uses only rows whose label was known before the refit day (t + H ≤ τ). Model comparison: the log-loss difference
is first averaged over the stocks of each day, then a block bootstrap over days is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import Panel, Segmentation
from .spread import ar_moments, signed_sqrt
from .theory import drawdown_cdf, drawdown_depth, effective_depth

Array = NDArray[np.float64]
EPS = 1e-6


def _rolling(a: Array, w: int) -> tuple[Array, Array]:
    """Rolling sum and count of finite observations in a window `w` (cumulative sums, NaN skipped)."""
    v = np.vstack([np.zeros((1,) + a.shape[1:]), np.cumsum(np.nan_to_num(a), axis=0)])
    c = np.vstack([np.zeros((1,) + a.shape[1:]), np.cumsum(np.isfinite(a), axis=0)])
    T = a.shape[0]
    lo = np.maximum(np.arange(1, T + 1) - w, 0)
    hi = np.arange(1, T + 1)
    return v[hi] - v[lo], c[hi] - c[lo]


def rolling_mean(a: Array, w: int, min_count: int | None = None) -> Array:
    """Causal rolling mean; NaN when the window holds fewer than `min_count` (default `w`) observations."""
    s, c = _rolling(a, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c >= (w if min_count is None else min_count), s / c, np.nan)


def trailing_std(r: Array, w: int = 60) -> Array:
    """Rolling standard deviation of returns over a window `w` (including day t); needs a full window."""
    s1, c = _rolling(r, w)
    s2, _ = _rolling(r * r, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / c) / (c - 1)
    return np.where(c >= w, np.sqrt(np.maximum(var, 0.0)), np.nan)


def forward_mean(a: Array, H: int) -> Array:
    """Mean of the *next* H values (t+1 … t+H) — only for building the HAR target, never as a feature."""
    T = a.shape[0]
    v = np.vstack([np.zeros((1,) + a.shape[1:]), np.cumsum(np.nan_to_num(a), axis=0)])
    c = np.vstack([np.zeros((1,) + a.shape[1:]), np.cumsum(np.isfinite(a), axis=0)])
    lo = np.arange(1, T + 1)
    hi = np.minimum(lo + H, T)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((c[hi] - c[lo]) >= H, (v[hi] - v[lo]) / H, np.nan)


@dataclass
class Features:
    """Panel features shared by all models: log prices, returns, σ₆₀, r² moments, drawdowns, spread, ρ̄, drift, VIX."""
    dates: pd.DatetimeIndex
    logp: Array
    r: Array
    seg: NDArray[np.int64]
    sigma60: Array
    r2: Array
    m5: Array
    m22: Array
    v252: Array
    dd: Array
    mkt_dd: Array
    spread_z: Array
    rho_bar: Array
    mu: Array
    sigma_mkt60: Array | None = None
    vix: Array | None = None
    vrp: Array | None = None

    @property
    def has_vix(self) -> bool:
        return self.vix is not None and np.isfinite(self.vix).mean() > 0.9


def _row_mean(a: Array) -> Array:
    ok = np.isfinite(a)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, a, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)


def _segment_rolling_max(logp: Array, seg: NDArray[np.int64], w: int) -> Array:
    out = np.full_like(logp, np.nan)
    df = pd.DataFrame(logp)
    for k in range(logp.shape[1]):
        col = df[k]
        ids = seg[:, k]
        for j in np.unique(ids[ids >= 0]):
            rows = np.flatnonzero(ids == j)
            out[rows, k] = col.iloc[rows].rolling(w, min_periods=1).max().to_numpy()
    return out


def build_features(panel: Panel, segmentation: Segmentation, vix: Array | None = None) -> Features:
    """Computes `Features` from the panel and segmentation; every feature in row t uses only data up to t inclusive.

    ρ̄ is the average correlation from the identity N·σ_p² = 1 + (N − 1)ρ̄ for standardized returns; the drift μ is
    the cumulative mean since the start of the sample (zero during the first year).
    """
    seg = segmentation.ids(panel.shape)
    logp = np.where(seg >= 0, panel.log_close(), np.nan)
    pairs = segmentation.pair_mask(panel.shape)
    r = np.full_like(logp, np.nan)
    r[1:] = np.where(pairs, logp[1:] - logp[:-1], np.nan)
    r2 = r * r

    dd = _segment_rolling_max(logp, seg, 252) - logp

    rm = _row_mean(r)
    idx = np.cumsum(np.nan_to_num(rm))
    mkt_dd = pd.Series(idx).rolling(252, min_periods=1).max().to_numpy() - idx
    sig_m60 = trailing_std(rm[:, None], 60)[:, 0]
    sig_m22 = np.sqrt(rolling_mean((rm * rm)[:, None], 22, min_count=15)[:, 0])
    vix_d = vrp = None
    if vix is not None:
        vix_d = np.asarray(vix, dtype=float) / 100.0 / np.sqrt(252.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            vrp = np.log(vix_d / sig_m22)

    mom = np.full(panel.shape[0], np.nan)
    with np.errstate(invalid="ignore"):
        mom[1:] = _row_mean(ar_moments(panel.high, panel.low, panel.close, valid=pairs))
    sp = signed_sqrt(rolling_mean(mom[:, None], 21, min_count=15)[:, 0])
    s = pd.Series(sp)
    spread_z = ((s - s.expanding(252).mean()) / s.expanding(252).std()).to_numpy()

    sig60 = trailing_std(r, 60)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = r / sig60
        n = np.isfinite(x).sum(axis=1).astype(float)
        p = _row_mean(x)
    pv = pd.Series(p).rolling(60, min_periods=40).var().to_numpy()
    nbar = pd.Series(n).rolling(60, min_periods=40).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_bar = (nbar * pv - 1.0) / (nbar - 1.0)

    s1 = np.cumsum(np.nan_to_num(r).sum(axis=1))
    cnt = np.cumsum(np.isfinite(r).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where((np.arange(len(cnt)) >= 252) & (cnt > 0), s1 / np.maximum(cnt, 1), 0.0)

    return Features(
        dates=panel.dates, logp=logp, r=r, seg=seg, sigma60=sig60, r2=r2,
        m5=rolling_mean(r2, 5, 3), m22=rolling_mean(r2, 22, 15), v252=rolling_mean(r2, 252, 126),
        dd=dd, mkt_dd=mkt_dd, spread_z=spread_z, rho_bar=rho_bar, mu=mu,
        sigma_mkt60=sig_m60, vix=vix_d, vrp=vrp,
    )


def implied_sigma(f: Features) -> Array:
    """Stock σ rescaled by the ratio of VIX to realized market volatility (NaN without VIX)."""
    if not f.has_vix:
        return np.full_like(f.sigma60, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return f.sigma60 * (f.vix / f.sigma_mkt60)[:, None]


def har_forecast(f: Features, H: int, cap: float = 50.0, ridge: float = 1e-6) -> Array:
    """σ forecast over H sessions with a HAR model (r², 5- and 22-day means) normalized by the 252-day variance.

    Coefficients are fitted on an expanding window lagged by H (only targets already known are used).
    """
    v = f.v252
    with np.errstate(invalid="ignore", divide="ignore"):
        X = np.stack([np.ones_like(v), f.r2 / v, f.m5 / v, f.m22 / v], axis=-1)
        y = forward_mean(f.r2, H) / v
    X = np.clip(X, 0.0, cap)
    y = np.clip(y, 0.0, cap)
    ok = np.isfinite(X).all(axis=-1) & np.isfinite(y)
    Xo = np.where(ok[..., None], X, 0.0)
    yo = np.where(ok, y, 0.0)
    Sxx = np.einsum("tki,tkj->tij", Xo, Xo)
    Sxy = np.einsum("tki,tk->ti", Xo, yo)
    Cxx = np.cumsum(Sxx, axis=0)
    Cxy = np.cumsum(Sxy, axis=0)
    n_rows = np.cumsum(ok.sum(axis=1))
    T = v.shape[0]
    beta = np.full((T, 4), np.nan)
    src = np.arange(T) - H
    usable = (src >= 0) & (n_rows[np.maximum(src, 0)] >= 2000)
    A = Cxx[src[usable]] + ridge * np.eye(4)
    beta[usable] = np.linalg.solve(A, Cxy[src[usable]][..., None])[..., 0]
    yhat = np.einsum("tki,ti->tk", np.nan_to_num(X), np.nan_to_num(beta))
    var = np.where(usable[:, None], v * np.maximum(yhat, 0.05), f.m22)
    return np.sqrt(np.where(np.isfinite(X).all(axis=-1) | ~usable[:, None], var, np.nan))


def failure_labels(f: Features, origins: NDArray[np.int64], H: int, D: float) -> Array:
    """Labels: 1 when within [t, t+H] the drawdown from the running maximum reached D; NaN across segments."""
    T, K = f.logp.shape
    Y = np.full((origins.size, K), np.nan)
    for i, t in enumerate(origins):
        w = f.logp[t : t + H + 1]
        same = (f.seg[t] >= 0) & (f.seg[t] == f.seg[t + H])
        dd = np.fmax.accumulate(w, axis=0) - w
        Y[i] = np.where(same, (dd.max(axis=0) >= D - 1e-12).astype(float), np.nan)
    return Y


def _logit(p: Array) -> Array:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic(X: Array, y: Array, ridge: float = 1e-2, iters: int = 50) -> tuple[Array, Array, Array]:
    """Logistic regression by Newton's method with a ridge penalty (intercept unpenalized); standardized features."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    b[0] = _logit(np.array([y.mean()]))[0]
    R = ridge * np.eye(Z.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ b)))
        g = Z.T @ (p - y) + R @ b
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + R
        step = np.linalg.solve(Hm, g)
        b -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b, mu, sd


def predict_logistic(model: tuple[Array, Array, Array], X: Array) -> Array:
    """Probabilities from a `fit_logistic` model."""
    b, mu, sd = model
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return 1.0 / (1.0 + np.exp(-(Z @ b)))


def log_loss(p: Array, y: Array) -> Array:
    """Log loss for each observation (p clipped to [10⁻⁶, 1 − 10⁻⁶])."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(p: Array, y: Array) -> float:
    """Area under the ROC curve from the rank statistic (ties get the average rank)."""
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ranks = (first + (counts + 1) / 2.0)[inv]
    n1 = y.sum()
    n0 = y.size - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def block_bootstrap_mean(d: Array, block: int, n_boot: int = 2000, seed: int = 0,
                         level: float = 0.95) -> tuple[float, float, float]:
    """Block bootstrap of the mean of series `d` (moving blocks of length `block`).

    Returns (mean, (lower, upper bound of the `level` interval), one-sided p for H₀: mean ≤ 0).
    """
    rng = np.random.default_rng(seed)
    n = d.size
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    p = float(np.mean(means - d.mean() >= d.mean()))
    return float(d.mean()), (float(lo), float(hi)), p


BENCHMARKS = ("climatology", "GBM (theory)", "logit σ")
MODELS = BENCHMARKS + ("theory+", "all modules", "MACHINE")
VIX_MODEL = "logit σ+VIX"

SPECS: dict[str, tuple[str, ...]] = {
    "σ": ("ln_sigma60",),
    "σ+theory": ("ln_sigma60", "theory_logit"),
    "σ+damage": ("ln_sigma60", "stock_drawdown"),
    "σ+market": ("ln_sigma60", "market_drawdown", "rho_bar"),
    "σ+liquidity": ("ln_sigma60", "spread_z"),
    "all modules": ("ln_sigma60", "theory_logit", "stock_drawdown", "market_drawdown", "rho_bar", "spread_z"),
}
VIX_SPECS: dict[str, tuple[str, ...]] = {
    "σ+VIX": ("ln_sigma60", "ln_vix"),
    "σ+VIX+VRP": ("ln_sigma60", "ln_vix", "vrp"),
    "σ+VIX+damage": ("ln_sigma60", "ln_vix", "stock_drawdown"),
}
_WINSORIZE = {"stock_drawdown", "market_drawdown", "rho_bar", "spread_z", "vrp",
              "cycle_re", "cycle_im", "ds_cycle_re", "ds_cycle_im", "mom_Sw_22", "mom_Sw_63", "ratio_Sw_5_66"}


def feature_specs(has_vix: bool) -> dict[str, tuple[str, ...]]:
    """Candidate feature sets for `select_spec` (with VIX variants when VIX is available)."""
    if not has_vix:
        return dict(SPECS)
    specs = {k: v for k, v in SPECS.items() if k != "all modules"}
    specs.update(VIX_SPECS)
    specs["all modules"] = SPECS["all modules"] + ("ln_vix", "vrp")
    return specs


@dataclass
class Backtest:
    """Walk-forward backtest result: labels and forecasts of all models on common (day, stock) rows."""
    L: float
    H: int
    dates: pd.DatetimeIndex
    y: Array
    p: dict[str, Array]
    origin: NDArray[np.int64]
    step: int
    coef: dict[str, Array] = field(default_factory=dict)
    choices: list[tuple[pd.Timestamp, str]] = field(default_factory=list)
    stock: NDArray[np.int64] | None = None

    def choice_counts(self) -> pd.Series:
        return pd.Series([c for _, c in self.choices]).value_counts()

    def scores(self) -> pd.DataFrame:
        """Table of log loss, Brier, skill relative to climatology, AUC and mean p for each model."""
        ll_c = log_loss(self.p["climatology"], self.y).mean()
        br_c = np.mean((self.p["climatology"] - self.y) ** 2)
        rows = []
        for m, p in self.p.items():
            ll = log_loss(p, self.y).mean()
            br = np.mean((p - self.y) ** 2)
            rows.append(dict(model=m, log_loss=ll, brier=br, skill_ll=1 - ll / ll_c, skill_brier=1 - br / br_c,
                             auc=auc(p, self.y), mean_p=p.mean()))
        return pd.DataFrame(rows).set_index("model")

    def compare(self, model: str = "MACHINE", against: str = "logit σ", seed: int = 0,
                since: int | None = None, until: int | None = None, level: float = 0.95) -> dict:
        """Comparison of two models: Δ log loss (> 0 = `model` better) with an interval from a bootstrap over days.

        The difference is first averaged over the stocks of each forecast day, and the block has length ⌈H/step⌉
        days to cover overlapping label windows. `rel_gain` is Δ divided by the benchmark's mean log loss.
        """
        m = np.ones(self.y.size, bool)
        if since is not None:
            m &= self.dates.year >= since
        if until is not None:
            m &= self.dates.year < until
        y = self.y[m]
        d = log_loss(self.p[against][m], y) - log_loss(self.p[model][m], y)
        per_day = pd.Series(d).groupby(self.origin[m]).mean().to_numpy()
        block = int(np.ceil(self.H / self.step))
        mean, ci, p = block_bootstrap_mean(per_day, block, seed=seed, level=level)
        return dict(model=model, benchmark=against, delta_ll=mean, ci95=ci, p_value=p,
                    rel_gain=mean / log_loss(self.p[against][m], y).mean())

    def by_year(self, model: str = "MACHINE", against: str = "logit σ") -> pd.Series:
        """Mean log-loss difference (benchmark − model) broken down by year."""
        d = log_loss(self.p[against], self.y) - log_loss(self.p[model], self.y)
        return pd.Series(d).groupby(self.dates.year).mean()

    def reliability(self, model: str, bins: int = 10) -> tuple[Array, Array, Array]:
        """Data for a calibration plot: mean p and event frequencies in quantile bins of p."""
        p = self.p[model]
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
        k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
        n = np.bincount(k, minlength=edges.size - 1)
        mp = np.bincount(k, weights=p, minlength=edges.size - 1) / np.maximum(n, 1)
        my = np.bincount(k, weights=self.y, minlength=edges.size - 1) / np.maximum(n, 1)
        return mp, my, n


def _is_state(c: str) -> bool:
    return c in _WINSORIZE or "_dir_" in c


def _design(C: dict[str, Array], cols: tuple[str, ...], fit_rows: NDArray[np.bool_], rows: NDArray[np.bool_]) -> tuple[Array, Array]:
    """Feature matrices for training and test rows; state features are winsorized at training-sample quantiles."""
    Xf, Xr = [], []
    for c in cols:
        a, b = C[c][fit_rows], C[c][rows]
        if _is_state(c):
            lo, hi = np.quantile(a, [0.01, 0.99])
            a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
        Xf.append(a), Xr.append(b)
    return np.column_stack(Xf), np.column_stack(Xr)


def _fit_spec(C: dict[str, Array], y: Array, cols: tuple[str, ...], fit_rows: NDArray, rows: NDArray, ridge: float) -> Array:
    Xf, Xr = _design(C, cols, fit_rows, rows)
    return predict_logistic(fit_logistic(Xf, y[fit_rows], ridge=ridge), Xr)


def select_spec(
    C: dict[str, Array], y: Array, origin: NDArray[np.int64], tau: int, H: int, val_days: int, ridge: float,
    specs: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Chooses a feature set on a past validation window (an H buffer between training and validation).

    The default is “σ”; another set wins only if it improves log loss by more than 0.1%.
    """
    specs = SPECS if specs is None else specs
    val = (origin + H <= tau) & (origin > tau - H - val_days)
    fit = origin <= tau - H - val_days - H
    if fit.sum() < 2000 or val.sum() < 500 or y[val].sum() < 20 or y[fit].sum() < 20:
        return "σ"
    losses = {s: log_loss(_fit_spec(C, y, cols, fit, val, ridge), y[val]).mean() for s, cols in specs.items()}
    best = min(losses, key=losses.get)
    return best if losses[best] < losses["σ"] * (1 - 1e-3) else "σ"


def run_backtest(
    f: Features, L: float, H: int, *, step: int = 5, refit: int = 63, burn_in: int = 756,
    warmup: int = 260, val_days: int = 504, ridge: float = 1.0, har: Array | None = None,
) -> Backtest:
    """Walk-forward backtest of the MACHINE model (feature set chosen on validation) and benchmarks (climatology, GBM theory, logit σ).

    Forecast days every `step` sessions from `warmup`; first forecasts after `burn_in`; refitting every `refit`
    sessions on rows with t + H ≤ τ. All models are evaluated on the same rows.
    """
    T, K = f.logp.shape
    D = float(drawdown_depth(L))
    origins = np.arange(warmup, T - H, step)
    Y = failure_labels(f, origins, H, D)
    sig_har = har_forecast(f, H) if har is None else har

    s60 = f.sigma60[origins]
    sh = sig_har[origins]
    mu = np.broadcast_to(f.mu[origins][:, None], Y.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_gbm = drawdown_cdf(H, s60, D, 0.0)
        p_th = drawdown_cdf(H, sh, effective_depth(D, sh), mu)
        cov = {
            "ln_sigma60": np.log(s60),
            "theory_logit": _logit(p_th),
            "stock_drawdown": f.dd[origins] / D,
            "market_drawdown": np.broadcast_to(f.mkt_dd[origins][:, None] / D, Y.shape),
            "rho_bar": np.broadcast_to(f.rho_bar[origins][:, None], Y.shape),
            "spread_z": np.broadcast_to(np.nan_to_num(f.spread_z[origins])[:, None], Y.shape),
        }
        if f.has_vix:
            cov["ln_vix"] = np.broadcast_to(np.log(f.vix[origins])[:, None], Y.shape)
            cov["vrp"] = np.broadcast_to(f.vrp[origins][:, None], Y.shape)
    specs = feature_specs(f.has_vix)
    valid = np.isfinite(Y) & np.isfinite(s60) & np.isfinite(sh) & np.all(
        [np.isfinite(v) for v in cov.values()], axis=0)

    rows_o = np.broadcast_to(origins[:, None], Y.shape)[valid]
    y = Y[valid]
    C = {k: v[valid] for k, v in cov.items()}

    models = MODELS[:-1] + ((VIX_MODEL,) if f.has_vix else ()) + MODELS[-1:]
    preds = {m: np.full(y.size, np.nan) for m in models}
    preds["GBM (theory)"] = p_gbm[valid]
    preds["theory+"] = p_th[valid]
    coef: dict[str, Array] = {}
    choices: list[tuple[pd.Timestamp, str]] = []
    for tau in range(burn_in, T - H, refit):
        test = (rows_o >= tau) & (rows_o < tau + refit)
        train = rows_o + H <= tau
        if not test.any() or train.sum() < 500 or y[train].sum() < 20:
            continue
        preds["climatology"][test] = y[train].mean()
        preds["logit σ"][test] = _fit_spec(C, y, specs["σ"], train, test, ridge)
        preds["all modules"][test] = _fit_spec(C, y, specs["all modules"], train, test, ridge)
        if f.has_vix:
            preds[VIX_MODEL][test] = _fit_spec(C, y, specs["σ+VIX"], train, test, ridge)
        spec = select_spec(C, y, rows_o, tau, H, val_days, ridge, specs)
        choices.append((f.dates[tau], spec))
        Xf, Xr = _design(C, specs[spec], train, test)
        model = fit_logistic(Xf, y[train], ridge=ridge)
        preds["MACHINE"][test] = predict_logistic(model, Xr)
        coef[spec] = model[0]
    keep = np.isfinite(preds["climatology"])
    return Backtest(
        L=L, H=H, dates=f.dates[rows_o[keep]], y=y[keep], p={m: v[keep] for m, v in preds.items()},
        origin=rows_o[keep], step=step, coef=coef, choices=choices,
    )


def format_backtest(bt: Backtest) -> str:
    """Text table of one task's results and the MACHINE vs benchmark comparisons."""
    sc = bt.scores()
    lines = [f"  Task: drawdown ≥ {bt.L:.0%} within {bt.H} sessions — {bt.y.size} forecasts "
             f"({bt.dates.min().year}–{bt.dates.max().year}), event frequency {bt.y.mean():.1%}",
             f"  {'model':<18} {'log-loss':>9} {'Brier':>8} {'skill LL':>9} {'skill B':>8} {'AUC':>6} {'mean p':>7}"]
    for m, r in sc.iterrows():
        lines.append(f"  {m:<18} {r.log_loss:>9.4f} {r.brier:>8.4f} {r.skill_ll:>+9.1%} {r.skill_brier:>+8.1%}"
                     f" {r.auc:>6.3f} {r.mean_p:>7.1%}")
    lines.append("  MACHINE vs the rest (Δ log-loss > 0 = machine better; block bootstrap over forecast days;"
                 " p₁ one-sided, verdict from CI95):")
    for b in BENCHMARKS + ("theory+", "all modules") + ((VIX_MODEL,) if VIX_MODEL in bt.p else ()):
        c = bt.compare("MACHINE", b)
        lines.append(f"    vs {b:<17} Δ = {c['delta_ll']:+.4f} ({c['rel_gain']:+.1%})  CI95 [{c['ci95'][0]:+.4f}; "
                     f"{c['ci95'][1]:+.4f}]  p₁ = {c['p_value']:.3f}  → {verdict_of(c)}")
    cnt = bt.choice_counts()
    lines.append("  Feature-set choices at refits: " + ", ".join(f"{k} ×{v}" for k, v in cnt.items()))
    return "\n".join(lines)


def verdict_of(c: dict) -> str:
    """Verdict from the 95% interval: “BETTER”, “WORSE” or “no significant difference”."""
    lo, hi = c["ci95"]
    return "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "no significant difference")
