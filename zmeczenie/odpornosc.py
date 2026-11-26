"""Odporność wyniku prognostycznego: mocniejsze benchmarki zmienności i testy wrażliwości wnioskowania.

Benchmarki: EWMA(r²), Parkinson, Yang–Zhang, HAR-RV z zakresem dnia, GARCH(1,1) i „najlepsza prosta
zmienność” (wszystkie razem). Testy: długość bloku bootstrapu, rok po roku, bez kryzysów, naiwny bootstrap.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .dane import Panel, Segmentation
from .prognoza import Backtest, Features, block_bootstrap_mean, log_loss, rolling_mean
from .szukanie import WINNER, _ewm, build_bank, evaluate, pairs_full

Array = NDArray[np.float64]


def yang_zhang(panel: Panel, valid_day: NDArray, n: int) -> Array:
    """Zmienność Yanga–Zhanga (2000) z okna n sesji: wariancja luki nocnej + k·wariancja O→C + (1 − k)·Rogers–Satchell."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, lh, ll, lc = (np.log(getattr(panel, a)) for a in ("open", "high", "low", "close"))
        prev_c = np.vstack([np.full((1, lc.shape[1]), np.nan), lc[:-1]])
        o = np.where(valid_day, lo - prev_c, np.nan)
        c = np.where(valid_day, lc - lo, np.nan)
        u, d = lh - lo, ll - lo
        rs = np.where(valid_day, u * (u - c) + d * (d - c), np.nan)

    def var(x):
        m1 = rolling_mean(x, n, min_count=n // 2)
        m2 = rolling_mean(x * x, n, min_count=n // 2)
        return np.maximum(m2 - m1 * m1, 0.0) * n / (n - 1)

    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return np.sqrt(var(o) + k * var(c) + (1 - k) * rolling_mean(rs, n, min_count=n // 2))


def garch_forecast(r: Array, H: int, *, refit: int = 252, start: int = 504,
                   a_grid=np.linspace(0.02, 0.16, 8), b_grid=np.linspace(0.78, 0.97, 8)) -> Array:
    """Prognoza średniej zmienności GARCH(1,1) na H sesji, liczona przyczynowo dla każdej spółki.

    Wariancja docelowa to średnia r² od początku próby (variance targeting). Parametry (a, b) są wybierane z siatki
    co `refit` sesji jako maksimum log-wiarygodności skumulowanej do tej chwili — wspólne dla przekroju.
    """
    T, K = r.shape
    ok = np.isfinite(r)
    r0 = np.where(ok, r, 0.0)
    cnt = np.cumsum(ok, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        target = np.cumsum(r0 * r0, axis=0) / np.maximum(cnt, 1)
    target = np.where(cnt >= 252, target, np.nan)
    grid = [(a, b) for a in a_grid for b in b_grid if a + b < 0.995]
    A = np.array([g[0] for g in grid])[:, None]
    B = np.array([g[1] for g in grid])[:, None]
    refits = list(range(start, T, refit))

    h = np.full((len(grid), K), np.nan)
    ll_cum = np.zeros(len(grid))
    chosen_at: dict[int, int] = {}
    for t in range(1, T):
        tgt = target[t - 1]
        new = np.isnan(h) & np.isfinite(tgt)
        h = np.where(new, tgt, h)
        upd = np.isfinite(tgt) & ok[t - 1]
        h = np.where(upd, tgt * (1 - A - B) + A * r0[t - 1] ** 2 + B * h, h)
        m = ok[t] & np.isfinite(h[0])
        if m.any():
            hh = h[:, m]
            ll_cum += -0.5 * np.sum(np.log(hh) + r0[t, m] ** 2 / hh, axis=1)
        if t in refits:
            chosen_at[t] = int(np.argmax(ll_cum))
    default = int(np.argmin((A[:, 0] - 0.07) ** 2 + (B[:, 0] - 0.91) ** 2))
    hv = np.full(K, np.nan)
    out = np.full((T, K), np.nan)
    gi = default
    for t in range(1, T):
        gi = chosen_at.get(t, gi)
        a, b = A[gi, 0], B[gi, 0]
        tgt = target[t - 1]
        hv = np.where(np.isnan(hv) & np.isfinite(tgt), tgt, hv)
        upd = np.isfinite(tgt) & ok[t - 1]
        hv = np.where(upd, tgt * (1 - a - b) + a * r0[t - 1] ** 2 + b * hv, hv)
        tgt_t = target[t]
        h_next = np.where(ok[t] & np.isfinite(tgt_t), tgt_t * (1 - a - b) + a * r0[t] ** 2 + b * hv, hv)
        phi = a + b
        avg = tgt_t + (h_next - tgt_t) * (1 - phi**H) / (H * (1 - phi))
        out[t] = np.sqrt(np.maximum(avg, 1e-12))
    return out


def vol_columns(panel: Panel, segmentation: Segmentation, f: Features, H: int) -> dict[str, Array]:
    """Kolumny log-zmienności dla benchmarków (EWMA, Parkinson, Yang–Zhang, zakres 1/5/22, GARCH na H)."""
    day = pairs_full(segmentation.pair_mask(panel.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        pk = np.where(day, np.log(panel.high / panel.low) ** 2 / (4 * np.log(2)), np.nan)
        cols = {
            "ln_ewm_r2_22": 0.5 * np.log(_ewm(f.r * f.r, 22)),
            "ln_ewm_park_22": 0.5 * np.log(_ewm(pk, 22)),
            "ln_yz_22": np.log(yang_zhang(panel, day, 22)),
            "ln_yz_60": np.log(yang_zhang(panel, day, 60)),
            "ln_pk_1": 0.5 * np.log(np.where(pk > 0, pk, np.nan)),
            "ln_pk_5": 0.5 * np.log(rolling_mean(pk, 5, min_count=3)),
            "ln_pk_22": 0.5 * np.log(rolling_mean(pk, 22, min_count=11)),
            "ln_garch_H": np.log(garch_forecast(f.r, H)),
        }
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in cols.items()}


BEST = ("ln_sigma60", "ln_ewm_r2_22", "ln_ewm_park_22", "ln_yz_22", "ln_pk_5", "ln_garch_H")
SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    WINNER: ("logit", ("ln_sigma60", "ln_ewm_Sw_22")),
    "EWMA(r²)": ("logit", ("ln_sigma60", "ln_ewm_r2_22")),
    "EWMA(r²) + Parkinson": ("logit", ("ln_sigma60", "ln_ewm_r2_22", "ln_ewm_park_22")),
    "Yang–Zhang 22+60": ("logit", ("ln_sigma60", "ln_yz_22", "ln_yz_60")),
    "HAR-RV z zakresem": ("logit", ("ln_sigma60", "ln_pk_1", "ln_pk_5", "ln_pk_22")),
    "GARCH(1,1)": ("logit", ("ln_sigma60", "ln_garch_H")),
    "najlepsza prosta zmienność": ("logit", BEST),
    "najlepsza + S_w": ("logit", BEST + ("ln_ewm_Sw_22",)),
}
VOL_BENCHMARKS = ("EWMA(r²)", "EWMA(r²) + Parkinson", "Yang–Zhang 22+60", "HAR-RV z zakresem", "GARCH(1,1)",
                  "najlepsza prosta zmienność")


def run_tasks(panel: Panel, segmentation: Segmentation, f: Features, tasks, **kw) -> list[Backtest]:
    """Backtesty wszystkich wariantów z `SPECS` dla listy zadań (L, H)."""
    bank = build_bank(panel, segmentation, f)
    out = []
    for L, H in tasks:
        bank.cols.update(vol_columns(panel, segmentation, f, H))
        out.append(evaluate(f, bank, L, H, SPECS, **kw))
    return out


def naive_iid_ci(bt: Backtest, model: str, against: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Przedział z naiwnego bootstrapu wierszy — wyłącznie dla porównania, jak bardzo zaniża niepewność."""
    d = log_loss(bt.p[against], bt.y) - log_loss(bt.p[model], bt.y)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return tuple(np.quantile(means, [0.025, 0.975]))


def per_day(bt: Backtest, model: str, against: str, mask: NDArray | None = None) -> Array:
    """Różnica log-loss (benchmark − model) uśredniona po spółkach każdego dnia prognozy."""
    d = log_loss(bt.p[against], bt.y) - log_loss(bt.p[model], bt.y)
    m = np.ones(d.size, bool) if mask is None else mask
    return pd.Series(d[m]).groupby(bt.origin[m]).mean().to_numpy()


def robustness(bt: Backtest, model: str = WINNER, against: str = "logit σ") -> dict:
    """Wrażliwość wyniku: naiwny bootstrap, bloki H / 4H / ~1 rok, rok po roku z dokładnym testem znaków, bez 2008–2009 i 2020."""
    base_block = int(np.ceil(bt.H / bt.step))
    d = per_day(bt, model, against)
    out = {"n_dni": int(d.size), "n_wierszy": int(bt.y.size), "srednia": float(d.mean())}
    lo, hi = naive_iid_ci(bt, model, against)
    out["ci_naiwny"] = (float(lo), float(hi))
    for name, blk in (("blok H", base_block), ("blok 4H", 4 * base_block), ("blok ~1 rok", 252 // bt.step)):
        m, ci, _ = block_bootstrap_mean(d, blk)
        out[f"ci_{name}"] = ci
    yrs = pd.Series(log_loss(bt.p[against], bt.y) - log_loss(bt.p[model], bt.y)).groupby(bt.dates.year).mean()
    pos, n = int((yrs > 0).sum()), int(yrs.size)
    out["lata_dodatnie"] = (pos, n)
    out["test_znakow_p"] = float(sum(comb(n, k) for k in range(pos, n + 1)) / 2**n)
    out["po_latach"] = yrs
    for name, years in (("bez 2008–2009", (2008, 2009)), ("bez 2020", (2020,)), ("bez 2008–09 i 2020", (2008, 2009, 2020))):
        mask = ~np.isin(bt.dates.year, years)
        dd = per_day(bt, model, against, mask)
        m, ci, _ = block_bootstrap_mean(dd, base_block)
        ll_b = log_loss(bt.p[against][mask], bt.y[mask]).mean()
        out[name] = (m / ll_b, ci)
    return out


def scale_metrics(bt: Backtest, model: str, against: str = "logit σ") -> dict:
    """Skala wyniku: log-loss, Brier i AUC obu modeli oraz ich względne różnice."""
    ll_m, ll_b = log_loss(bt.p[model], bt.y).mean(), log_loss(bt.p[against], bt.y).mean()
    br_m, br_b = np.mean((bt.p[model] - bt.y) ** 2), np.mean((bt.p[against] - bt.y) ** 2)
    sc = bt.scores()
    return dict(ll_bench=ll_b, ll_model=ll_m, delta_ll=ll_b - ll_m, rel_ll=(ll_b - ll_m) / ll_b,
                brier_bench=br_b, brier_model=br_m, rel_brier=(br_b - br_m) / br_b,
                auc_bench=sc.loc[against, "auc"], auc_model=sc.loc[model, "auc"])


def format_report(sets: dict[str, list[Backtest]]) -> str:
    from .prognoza import verdict_of
    lines = ["ODPORNOŚĆ WYNIKU I MOCNIEJSZE BENCHMARKI ZMIENNOŚCI", ""]
    for label, bts in sets.items():
        lines += [f"=== Zbiór {label} ===", ""]
        lines.append("A. Skala zysku „σ + EWMA(S_w)” vs „logit σ” (zysk = względny spadek średniego log-loss):")
        for bt in bts:
            s = scale_metrics(bt, WINNER)
            lines.append(f"   H = {bt.H:>3}: log-loss {s['ll_bench']:.4f} → {s['ll_model']:.4f} (Δ {s['delta_ll']:+.4f}, "
                         f"{s['rel_ll']:+.2%}); Brier {s['brier_bench']:.4f} → {s['brier_model']:.4f} ({s['rel_brier']:+.2%}); "
                         f"AUC {s['auc_bench']:.3f} → {s['auc_model']:.3f}")
        lines += ["", "B. Wnioskowanie (Δ log-loss > 0 = model lepszy; przedziały 95%):"]
        for bt in bts:
            r = robustness(bt)
            lines.append(f"   H = {bt.H:>3}: {r['n_wierszy']} wierszy, ale tylko {r['n_dni']} dni prognozy; średnia Δ {r['srednia']:+.4f}")
            w_naive = r["ci_naiwny"][1] - r["ci_naiwny"][0]
            w_year = r["ci_blok ~1 rok"][1] - r["ci_blok ~1 rok"][0]
            lines.append(f"      naiwny (wiersze iid): [{r['ci_naiwny'][0]:+.4f}; {r['ci_naiwny'][1]:+.4f}]"
                         f"   — {w_year / w_naive:.1f}× węższy niż po datach z rocznymi blokami")
            for k in ("blok H", "blok 4H", "blok ~1 rok"):
                lo, hi = r[f"ci_{k}"]
                lines.append(f"      po datach, {k:<12}: [{lo:+.4f}; {hi:+.4f}]  {'> 0' if lo > 0 else 'obejmuje 0'}")
            pos, n = r["lata_dodatnie"]
            lines.append(f"      lata z zyskiem: {pos}/{n} (test znaków p = {r['test_znakow_p']:.4f})")
            for k in ("bez 2008–2009", "bez 2020", "bez 2008–09 i 2020"):
                g, (lo, hi) = r[k]
                lines.append(f"      {k:<20}: zysk {g:+.2%}, CI [{lo:+.4f}; {hi:+.4f}] {'> 0' if lo > 0 else 'obejmuje 0'}")
        short = {"LEPSZA": "lepszy", "GORSZA": "gorszy", "bez istotnej różnicy": "remis"}

        def cell(model: str, against: str, bt: Backtest) -> str:
            c = bt.compare(model, against)
            return f"{c['rel_gain']:+.2%} {short[verdict_of(c)]}"

        lines += ["", f"C. „{WINNER}” wobec mocniejszych benchmarków zmienności (zysk względny log-loss, CI 95% po datach):",
                  f"   {'benchmark':<32}" + "".join(f"{'H = ' + str(bt.H):>18}" for bt in bts)]
        for m in VOL_BENCHMARKS:
            lines.append(f"   {m:<32}" + "".join(f"{cell(WINNER, m, bt):>18}" for bt in bts))
        lines.append(f"   {'(S_w dodany do najlepszej)':<32}"
                     + "".join(f"{cell('najlepsza + S_w', 'najlepsza prosta zmienność', bt):>18}" for bt in bts))
        lines.append("")
    return "\n".join(lines)
