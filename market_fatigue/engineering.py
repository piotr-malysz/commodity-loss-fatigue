"""Bridge-engineering fatigue tools tested as drawdown predictors.

Two tools from steel-bridge fatigue assessment are carried over literally and evaluated with the registered
walk-forward machinery (registered modules are only imported):

* Rainflow cycle counting (Endo; ASTM E1049, three-point algorithm) on each stock's log closes, run as a stream so
  a cycle is booked on the day its closing turning point is confirmed, followed by the damage-equivalent range of
  EN 1993-1-9 / EN 1993-2, Δ_eq = (Σ nᵢ·Δᵢᵐ / N)^(1/m) over 252 sessions, with the two slopes of the Eurocode S–N
  curve (m = 3 above the knee, m = 5 below it), and "rainflow filtering": the yearly count of cycles larger than
  k·σ₆₀.
* Palmgren–Miner damage with repair: Σ r²/D² accumulated since the stock last failed (a drawdown of L_ref from the
  running maximum), and the age since that failure. In a material, damage only grows until fracture; for a
  martingale price the remaining life depends on the current drawdown and σ alone, so this is the direct test of
  memory.
* Four structural formulas read with market variables: the deflection curve of a beam (EI·w'' = −M → curvature
  of the log-price path), the main-cable tension of a suspension bridge (H = qL²/8f → load σ², span since the
  peak, sag = drawdown), Euler's critical load (P_cr = π²EI/(KL)² → rise above the yearly low against the length
  of the rise) and the natural frequency f = √(k/m)/2π (stiffness of the pull back to the 50-session mean, with
  Rice's zero-crossing rate).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import robustness, search
from .benchmarks import _cmp
from .data import Panel, Segmentation
from .forecast import Backtest, Features, rolling_mean, verdict_of
from .theory import drawdown_depth

Array = NDArray[np.float64]


def rainflow(points, include_residual: bool = True) -> list[tuple[float, float]]:
    """ASTM E1049 three-point rainflow count of a sequence of turning points: list of (range, count)."""
    out: list[tuple[float, float]] = []
    for _, r, c in rainflow_stream(np.asarray(points, dtype=float), np.arange(len(points))):
        out.append((r, c))
    if include_residual:
        stack = _residual(np.asarray(points, dtype=float))
        out += [(abs(stack[i + 1] - stack[i]), 0.5) for i in range(len(stack) - 1)]
    return out


def _residual(points: Array) -> list[float]:
    stack: list[float] = []
    for x in points:
        stack.append(float(x))
        while len(stack) >= 3:
            X, Y = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                stack.pop(0)
            else:
                del stack[-3:-1]
    return stack


def rainflow_stream(points: Array, times: NDArray) -> list[tuple[int, float, float]]:
    """Streaming three-point rainflow: (booking time, range, count) for every cycle or half-cycle closed so far.

    `times[i]` is the session on which turning point i becomes known; residual half-cycles that are still open
    are not booked, so the stream never uses the future.
    """
    stack: list[float] = []
    booked: list[tuple[int, float, float]] = []
    for x, t in zip(points, times):
        stack.append(float(x))
        while len(stack) >= 3:
            X, Y = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                booked.append((int(t), Y, 0.5))
                stack.pop(0)
            else:
                booked.append((int(t), Y, 1.0))
                del stack[-3:-1]
    return booked


def turning_points(x: Array) -> tuple[Array, NDArray[np.int64]]:
    """Start point plus local extrema of a path, with the index on which each extremum is confirmed (next move)."""
    d = np.diff(x)
    s = np.sign(d)
    for i in range(1, s.size):
        if s[i] == 0:
            s[i] = s[i - 1]
    turn = np.flatnonzero((s[1:] != s[:-1]) & (s[1:] != 0) & (s[:-1] != 0)) + 1
    idx = np.r_[0, turn]
    known = np.r_[0, turn + 1]
    return x[idx], known


def rainflow_features(f: Features, window: int = 252, ms=(3.0, 5.0), big: float = 5.0) -> dict[str, Array]:
    """Causal rainflow features per stock and day: ln Δ_eq(m) over `window` sessions and ln(1 + yearly big cycles)."""
    T, K = f.logp.shape
    dam = {m: np.zeros((T, K)) for m in ms}
    nbig = np.zeros((T, K))
    valid = np.isfinite(f.logp)
    for k in range(K):
        seg = f.seg[:, k]
        for j in np.unique(seg[seg >= 0]):
            rows = np.flatnonzero(seg == j)
            x = f.logp[rows, k]
            if x.size < 10:
                continue
            pts, known = turning_points(x)
            for t_rel, rng, cnt in rainflow_stream(pts, known):
                t = rows[min(t_rel, rows.size - 1)]
                for m in ms:
                    dam[m][t, k] += cnt * rng**m
                s = f.sigma60[t, k]
                if np.isfinite(s) and rng >= big * s:
                    nbig[t, k] += cnt
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for m in ms:
            a = np.where(valid, dam[m], np.nan)
            out[f"ln_rf_eq{int(m)}"] = np.log(rolling_mean(a, window, window // 2)) / m
        b = np.where(valid, nbig, np.nan)
        out["rf_big"] = np.log1p(rolling_mean(b, window, window // 2) * window)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def miner_since_failure(f: Features, L_ref: float = 0.20) -> dict[str, Array]:
    """Σ r²/D² and the age since the last drawdown of `L_ref` (from the segment start before the first one)."""
    D = float(drawdown_depth(L_ref))
    T, K = f.logp.shape
    dmg = np.full((T, K), np.nan)
    age = np.full((T, K), np.nan)
    for k in range(K):
        seg = f.seg[:, k]
        for j in np.unique(seg[seg >= 0]):
            rows = np.flatnonzero(seg == j)
            x = f.logp[rows, k]
            r2 = np.r_[0.0, np.diff(x) ** 2]
            peak, acc, a0 = x[0], 0.0, 0
            for i in range(rows.size):
                acc += r2[i]
                peak = max(peak, x[i])
                if peak - x[i] >= D:
                    peak, acc, a0 = x[i], 0.0, i
                dmg[rows[i], k] = acc / D**2
                age[rows[i], k] = i - a0
    with np.errstate(divide="ignore"):
        return {"ln_miner_repair": np.log(np.maximum(dmg, 1e-6)), "ln_age": np.log1p(age)}


def _same_segment_window(seg: NDArray[np.int64], w: int) -> NDArray[np.bool_]:
    """(T, K) mask: the last `w` sessions up to t lie in one segment."""
    T, K = seg.shape
    out = np.zeros((T, K), bool)
    if T < w:
        return out
    v = np.lib.stride_tricks.sliding_window_view(seg, w, axis=0)
    out[w - 1:] = (v.min(axis=-1) == v.max(axis=-1)) & (v.min(axis=-1) >= 0)
    return out


def beam_curvature(f: Features, w: int = 126) -> Array:
    """Euler–Bernoulli analogue EI·w'' = −M: least-squares curvature of the log-price path over `w` sessions,
    as the change of slope across the window in units of σ₆₀."""
    t = np.arange(w, dtype=float)
    X = np.column_stack([np.ones(w), t, t * t])
    wc = np.linalg.pinv(X)[2]
    T, K = f.logp.shape
    c = np.full((T, K), np.nan)
    if T >= w:
        c[w - 1:] = np.einsum("tkw,w->tk", np.lib.stride_tricks.sliding_window_view(f.logp, w, axis=0), wc)
    c = np.where(_same_segment_window(f.seg, w), c, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(2.0 * c * w * w / f.sigma60, -50.0, 50.0)


def _excursions(f: Features, window: int = 252) -> tuple[Array, Array, Array, Array]:
    """Per stock: sessions since and depth below the running peak of the segment, sessions since and rise above
    the minimum of the last `window` sessions (monotone deque, causal)."""
    from collections import deque

    T, K = f.logp.shape
    span = np.full((T, K), np.nan)
    sag = np.full((T, K), np.nan)
    since_low = np.full((T, K), np.nan)
    rise = np.full((T, K), np.nan)
    for k in range(K):
        seg = f.seg[:, k]
        for j in np.unique(seg[seg >= 0]):
            rows = np.flatnonzero(seg == j)
            x = f.logp[rows, k]
            peak, ipk = -np.inf, 0
            dq: deque[int] = deque()
            for i in range(rows.size):
                if x[i] >= peak:
                    peak, ipk = x[i], i
                span[rows[i], k] = i - ipk
                sag[rows[i], k] = peak - x[i]
                while dq and x[dq[-1]] >= x[i]:
                    dq.pop()
                dq.append(i)
                if dq[0] <= i - window:
                    dq.popleft()
                since_low[rows[i], k] = i - dq[0]
                rise[rows[i], k] = x[i] - x[dq[0]]
    return span, sag, since_low, rise


def cable_tension(f: Features, span: Array, sag: Array) -> Array:
    """Suspension-cable analogue H = q·L²/(8f): load q = σ₆₀², span L = sessions since the peak (+1), sag f = the
    drawdown from it (floored at σ₆₀/4); returned as ln H."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = f.sigma60
        return np.log(s * s * (span + 1.0) ** 2 / (8.0 * np.maximum(sag, 0.25 * s)))


def euler_load_ratio(f: Features, since_low: Array, rise: Array) -> Array:
    """Euler buckling analogue P/P_cr with P_cr = π²EI/(KL)², K = 1, EI = 1: load P = rise above the 252-session
    low in σ₆₀ units, length L = sessions since that low; returned as ln(1 + P/P_cr)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.maximum(rise, 0.0) / f.sigma60
        return np.log1p(P * since_low**2 / np.pi**2)


def natural_frequency(f: Features, ma: int = 50, window: int = 252) -> tuple[Array, Array]:
    """f_n = √(k/m)/2π with m = 1 and stiffness k = −ln φ, φ the AR(1) coefficient of the deviation from the
    `ma`-session mean over `window` sessions; plus Rice's zero-crossing rate of that deviation."""
    m_ = rolling_mean(f.logp, ma, ma)
    x = np.where(_same_segment_window(f.seg, ma), f.logp - m_, np.nan)
    x1 = np.vstack([np.full((1, x.shape[1]), np.nan), x[:-1]])
    num = rolling_mean(x * x1, window, window // 2)
    den = rolling_mean(x1 * x1, window, window // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.clip(num / den, 1e-3, 0.999)
        fn = np.log(np.sqrt(-np.log(phi)) / (2 * np.pi))
        cross = np.where(np.isfinite(x) & np.isfinite(x1), (np.sign(x) != np.sign(x1)).astype(float), np.nan)
    return np.where(np.isfinite(num / den), fn, np.nan), rolling_mean(cross, window, window // 2)


def structural_features(f: Features) -> dict[str, Array]:
    span, sag, since_low, rise = _excursions(f)
    fn, nu0 = natural_frequency(f)
    out = {"beam_curv": beam_curvature(f), "ln_cable_H": cable_tension(f, span, sag),
           "ln_euler": euler_load_ratio(f, since_low, rise), "ln_fn": fn, "nu0": nu0}
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "HAR-RV with range": robustness.SPECS["HAR-RV with range"],
    "best simple volatility": robustness.SPECS["best simple volatility"],
    "σ + beam curvature": ("logit", ("ln_sigma60", "beam_curv")),
    "σ + cable tension": ("logit", ("ln_sigma60", "ln_cable_H")),
    "σ + Euler load ratio": ("logit", ("ln_sigma60", "ln_euler")),
    "σ + natural frequency": ("logit", ("ln_sigma60", "ln_fn", "nu0")),
    "best + four formulas": ("logit", robustness.BEST + ("beam_curv", "ln_cable_H", "ln_euler", "ln_fn", "nu0")),
    "σ + rainflow Δ_eq (m = 3)": ("logit", ("ln_sigma60", "ln_rf_eq3")),
    "σ + rainflow Δ_eq (m = 5)": ("logit", ("ln_sigma60", "ln_rf_eq5")),
    "σ + rainflow filtering": ("logit", ("ln_sigma60", "rf_big")),
    "σ + Miner with repair": ("logit", ("ln_sigma60", "ln_miner_repair", "ln_age")),
    "best + rainflow": ("logit", robustness.BEST + ("ln_rf_eq3", "ln_rf_eq5", "rf_big")),
    "best + Miner with repair": ("logit", robustness.BEST + ("ln_miner_repair", "ln_age")),
}


def run(panel: Panel, segmentation: Segmentation, f: Features, tasks=search.TASKS) -> list[Backtest]:
    bank = search.build_bank(panel, segmentation, f)
    bank.cols.update(rainflow_features(f))
    bank.cols.update(miner_since_failure(f))
    bank.cols.update(structural_features(f))
    out = []
    for L, H in tasks:
        bank.cols.update(robustness.vol_columns(panel, segmentation, f, H))
        out.append(search.evaluate(f, bank, L, H, SPECS))
    return out


def format_report(sets: dict[str, list[Backtest]]) -> str:
    short = {"BETTER": "better", "WORSE": "worse", "no significant difference": "tie"}
    lines = ["BRIDGE-ENGINEERING TOOLS AND FORMULAS AS DRAWDOWN PREDICTORS — walk-forward, same rows, bootstrap over days", ""]
    for label, bts in sets.items():
        lines += [f"=== Set: {label} ===", ""]
        for bt in bts:
            sc = bt.scores()
            lines.append(f"  L = {bt.L:.0%}, H = {bt.H}: {bt.y.size} forecasts, event frequency {bt.y.mean():.1%}")
            lines.append(f"    {'model':<28} {'log-loss':>9} {'skill LL':>9} {'AUC':>6}")
            for m in ("logit σ",) + tuple(SPECS):
                r = sc.loc[m]
                lines.append(f"    {m:<28} {r.log_loss:>9.4f} {r.skill_ll:>+9.1%} {r.auc:>6.3f}")
            lines.append("")
        for against in ("logit σ", "best simple volatility"):
            lines.append(f"  Relative log-loss gain against “{against}” (CI95 by day, block H; [·] = ~1-year blocks):")
            lines.append(f"    {'model':<28}" + "".join(f"{'H = ' + str(bt.H):>30}" for bt in bts))
            for m in SPECS:
                if m == against:
                    continue
                cells = []
                for bt in bts:
                    c, cy = _cmp(bt, m, against), _cmp(bt, m, against, year_blocks=True)
                    cells.append(f"{c['rel_gain']:+.2%} {short[verdict_of(c)]} [{short[verdict_of(cy)]}]")
                lines.append(f"    {m:<28}" + "".join(f"{x:>30}" for x in cells))
            lines.append("")
    return "\n".join(lines)


def to_frame(sets: dict[str, list[Backtest]]) -> pd.DataFrame:
    rows = []
    for label, bts in sets.items():
        for bt in bts:
            sc = bt.scores()
            for m in sc.index:
                row = dict(set=label, L=bt.L, H=bt.H, model=m, **sc.loc[m].to_dict())
                for against in ("logit σ", "best simple volatility"):
                    if m != against:
                        c = bt.compare(m, against)
                        row[f"gain_vs_{against}"] = c["rel_gain"]
                        row[f"ci_lo_vs_{against}"], row[f"ci_hi_vs_{against}"] = c["ci95"]
                rows.append(row)
    return pd.DataFrame(rows)
