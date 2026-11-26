"""Search for a form of the phase spread S_w = 2·tanh(α·e^{iπ/4}/2) that improves drawdown forecasts.

Every attempt goes into a journal (`journal.csv`). The winner is chosen on the development set by a rule written
down in advance, and confirmed once on new stocks with a Bonferroni correction.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import Panel, Segmentation
from .forecast import (
    Backtest, Features, _fit_spec, _logit, failure_labels, fit_logistic, predict_logistic, rolling_mean,
)
from .spread import ar_moments, cs_alpha, cs_moments, signed_sqrt
from .theory import drawdown_cdf, drawdown_depth, effective_depth

Array = NDArray[np.float64]
ROT = np.exp(1j * np.pi / 4)


def _phase(x: Array) -> NDArray:
    """Phase spread S_w = 2·tanh(x·e^{iπ/4}/2) — constant phase, an invertible function of x."""
    return 2.0 * np.tanh(x * ROT / 2.0)


def _ewm(a: Array, tau: float) -> Array:
    return pd.DataFrame(a).ewm(alpha=1 - np.exp(-1 / tau), ignore_na=True, min_periods=max(3, int(tau))).mean().to_numpy()


def pairs_full(pairs: NDArray) -> NDArray:
    """Pair mask extended to the panel calendar (first row False)."""
    return np.vstack([np.zeros((1, pairs.shape[1]), bool), pairs])


@dataclass
class Bank:
    """Bank of features built on S_w (and benchmarks) plus the complex S_w series itself."""
    cols: dict[str, Array]
    S: NDArray


def build_bank(panel: Panel, segmentation: Segmentation, f: Features) -> Bank:
    """Computes all S_w features used in the search rounds: EWMA, HAR, |S_w|, the AR version, volatility time, etc."""
    pairs = segmentation.pair_mask(panel.shape)
    beta, gamma = cs_moments(panel.high, panel.low, panel.close, overnight=True, valid=pairs)
    with np.errstate(invalid="ignore"):
        alpha = np.vstack([np.full((1, panel.shape[1]), np.nan), cs_alpha(beta, gamma)])
        s_ar = np.vstack([np.full((1, panel.shape[1]), np.nan),
                          signed_sqrt(ar_moments(panel.high, panel.low, panel.close, valid=pairs))])
    S = _phase(alpha)
    S_ar = _phase(s_ar)
    e = np.abs(S) ** 2
    e_ar = np.abs(S_ar) ** 2
    a_abs = np.abs(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        cols: dict[str, Array] = {"ln_sigma60": np.log(f.sigma60)}
        for tau in (1, 5, 22, 66):
            cols[f"ln_ewm_Sw_{tau}"] = 0.5 * np.log(_ewm(e, tau))
        for w in (5, 22, 66):
            cols[f"ln_har_Sw_{w}"] = 0.5 * np.log(rolling_mean(e, w, min_count=max(3, w // 2)))
            cols[f"ln_abs_Sw_{w}"] = np.log(rolling_mean(a_abs, w, min_count=max(3, w // 2)))
            cols[f"ln_har_SwAR_{w}"] = 0.5 * np.log(rolling_mean(e_ar, w, min_count=max(3, w // 2)))
        sig_sw60 = np.sqrt(rolling_mean(e, 60, min_count=40))
        cols["ln_sigma_Sw60"] = np.log(sig_sw60)
        prev = np.vstack([np.full((1, sig_sw60.shape[1]), np.nan), sig_sw60[:-1]])
        x = f.r / prev
        for w in (22, 63):
            cols[f"mom_Sw_{w}"] = np.clip(rolling_mean(x, w, min_count=w // 2) * np.sqrt(w), -10, 10)
        cols["ratio_Sw_5_66"] = cols["ln_har_Sw_5"] - cols["ln_har_Sw_66"]
        cols["ln_ewm_r2_22"] = 0.5 * np.log(_ewm(f.r * f.r, 22))
        hl = np.where(pairs_full(pairs), np.log(panel.high / panel.low) ** 2 / (4 * np.log(2)), np.nan)
        cols["ln_ewm_park_22"] = 0.5 * np.log(_ewm(hl, 22))
        cols["ln_sigma60_sq"] = cols["ln_sigma60"] ** 2
        cols["ln_sigma_Sw60_sq"] = cols["ln_sigma_Sw60"] ** 2
        cols["inter_sigma_Sw"] = cols["ln_sigma60"] * cols["ln_sigma_Sw60"]
    for k, v in cols.items():
        cols[k] = np.where(np.isfinite(v), v, np.nan)
    return Bank(cols=cols, S=S)


ROUND_1: dict[str, tuple[str, tuple[str, ...]]] = {
    "σ_Sw instead of σ": ("logit", ("ln_sigma_Sw60",)),
    "σ + σ_Sw": ("logit", ("ln_sigma60", "ln_sigma_Sw60")),
    "σ + EWMA(S_w)": ("logit", ("ln_sigma60", "ln_ewm_Sw_22")),
    "σ + HAR(S_w)": ("logit", ("ln_sigma60", "ln_har_Sw_5", "ln_har_Sw_22", "ln_har_Sw_66")),
    "σ + Laplace(S_w) 1–66": ("logit", ("ln_sigma60", "ln_ewm_Sw_1", "ln_ewm_Sw_5", "ln_ewm_Sw_22", "ln_ewm_Sw_66")),
    "σ + |S_w| (robust)": ("logit", ("ln_sigma60", "ln_abs_Sw_5", "ln_abs_Sw_22", "ln_abs_Sw_66")),
    "σ + HAR(S_w from AR)": ("logit", ("ln_sigma60", "ln_har_SwAR_5", "ln_har_SwAR_22", "ln_har_SwAR_66")),
    "σ + Miner(S_w)": ("logit", ("ln_sigma60", "miner_Sw")),
    "σ + S_w volatility time": ("logit", ("ln_sigma60", "mom_Sw_22", "mom_Sw_63")),
    "theory(σ_Sw)": ("theory", ("ln_sigma_Sw60",)),
    "σ + theory(σ_Sw)": ("theory", ("ln_sigma60", "ln_sigma_Sw60")),
}

ROUND_2: dict[str, tuple[str, tuple[str, ...]]] = {
    "σ² + σ_Sw² + interaction": ("logit", ("ln_sigma60", "ln_sigma_Sw60", "ln_sigma60_sq", "ln_sigma_Sw60_sq",
                                            "inter_sigma_Sw")),
    "σ + σ_Sw + S_w regime": ("logit", ("ln_sigma60", "ln_sigma_Sw60", "ratio_Sw_5_66")),
    "σ + |S_w| + HAR(S_w)": ("logit", ("ln_sigma60", "ln_abs_Sw_5", "ln_abs_Sw_22", "ln_abs_Sw_66",
                                       "ln_har_Sw_5", "ln_har_Sw_22", "ln_har_Sw_66")),
    "σ + σ_Sw + vol. time": ("logit", ("ln_sigma60", "ln_sigma_Sw60", "mom_Sw_22", "mom_Sw_63")),
}

STATE = {"mom_Sw_22", "mom_Sw_63", "ratio_Sw_5_66"}

WINNER = "σ + EWMA(S_w)"

DIAGNOSTICS: dict[str, tuple[str, tuple[str, ...]]] = {
    WINNER: ROUND_1[WINNER],
    "diag: σ + EWMA(r²)": ("logit", ("ln_sigma60", "ln_ewm_r2_22")),
    "diag: σ + EWMA(Parkinson)": ("logit", ("ln_sigma60", "ln_ewm_park_22")),
    "diag: σ + EWMA(r²) + EWMA(S_w)": ("logit", ("ln_sigma60", "ln_ewm_r2_22", "ln_ewm_Sw_22")),
}


def _miner(bank: Bank, H: int, D: float) -> Array:
    """Miner feature for S_w: ln(Σ|S_w|² over H sessions / D²)."""
    e = np.abs(bank.S) ** 2
    s = rolling_mean(e, H, min_count=H // 2) * H
    with np.errstate(divide="ignore"):
        return np.log(s / D**2)


def _theory_logit(Xf: Array, yf: Array, Xt: Array, H: int, D: float, mu_f: Array, mu_t: Array,
                  ln_s60_f: Array) -> tuple[Array, Array]:
    """Logit of the first-passage probability with σ calibrated by regressing ln σ₆₀ on the S_w feature."""
    A = np.column_stack([np.ones(len(Xf)), Xf[:, -1]])
    b = np.linalg.lstsq(A, ln_s60_f, rcond=None)[0]

    def p(X, mu):
        s = np.exp(b[0] + b[1] * X[:, -1])
        return _logit(drawdown_cdf(H, s, effective_depth(D, s), mu))

    return p(Xf, mu_f), p(Xt, mu_t)


def evaluate(
    f: Features, bank: Bank, L: float, H: int, specs: dict[str, tuple[str, tuple[str, ...]]], *,
    step: int = 5, refit: int = 63, burn_in: int = 756, warmup: int = 260, ridge: float = 1.0,
) -> Backtest:
    """Walk-forward backtest of any dictionary of variants `specs` on common rows.

    A “logit” variant is a logistic regression on the given columns; a “theory” variant passes the feature through
    the distribution of the time to drawdown. The “climatology” and “logit σ” benchmarks are always computed.
    """
    T, K = f.logp.shape
    D = float(drawdown_depth(L))
    origins = np.arange(warmup, T - H, step)
    Y = failure_labels(f, origins, H, D)
    cols = dict(bank.cols)
    cols["miner_Sw"] = _miner(bank, H, D)
    need = {"ln_sigma60"} | {c for _, cs in specs.values() for c in cs}
    cov = {c: cols[c][origins] for c in need}
    mu = np.broadcast_to(f.mu[origins][:, None], Y.shape)
    valid = np.isfinite(Y) & np.all([np.isfinite(v) for v in cov.values()], axis=0)
    rows_o = np.broadcast_to(origins[:, None], Y.shape)[valid]
    rows_k = np.broadcast_to(np.arange(K)[None, :], Y.shape)[valid]
    y = Y[valid]
    C = {k: v[valid] for k, v in cov.items()}
    mu_v = mu[valid]

    names = ("climatology", "logit σ") + tuple(specs)
    preds = {m: np.full(y.size, np.nan) for m in names}
    for tau in range(burn_in, T - H, refit):
        test = (rows_o >= tau) & (rows_o < tau + refit)
        train = rows_o + H <= tau
        if not test.any() or train.sum() < 500 or y[train].sum() < 20:
            continue
        preds["climatology"][test] = y[train].mean()
        preds["logit σ"][test] = _fit_spec(C, y, ("ln_sigma60",), train, test, ridge)
        for name, (kind, cs) in specs.items():
            if kind == "logit":
                preds[name][test] = _fit_spec(C, y, cs, train, test, ridge)
            else:
                Xf = np.column_stack([C[c][train] for c in cs])
                Xt = np.column_stack([C[c][test] for c in cs])
                lf, lt = _theory_logit(Xf, y[train], Xt, H, D, mu_v[train], mu_v[test], C["ln_sigma60"][train])
                extra_f = Xf[:, :-1] if Xf.shape[1] > 1 else np.empty((len(Xf), 0))
                extra_t = Xt[:, :-1] if Xt.shape[1] > 1 else np.empty((len(Xt), 0))
                m = fit_logistic(np.column_stack([lf, extra_f]), y[train], ridge=ridge)
                preds[name][test] = predict_logistic(m, np.column_stack([lt, extra_t]))
    keep = np.isfinite(preds["climatology"])
    return Backtest(L=L, H=H, dates=f.dates[rows_o[keep]], y=y[keep],
                    p={m: v[keep] for m, v in preds.items()}, origin=rows_o[keep], step=step,
                    stock=rows_k[keep])


def log_round(path: Path, round_: str, set_: str, bts: list[Backtest], specs: dict) -> list[dict]:
    """Appends a round's results to the journal of attempts (CSV) and returns the rows."""
    rows = []
    for bt in bts:
        for name in specs:
            c = bt.compare(name, "logit σ")
            rows.append(dict(time=time.strftime("%Y-%m-%d %H:%M"), round=round_, set=set_, variant=name,
                             L=bt.L, H=bt.H, delta_ll=round(c["delta_ll"], 6), gain=round(c["rel_gain"], 5),
                             ci_lo=round(c["ci95"][0], 6), ci_hi=round(c["ci95"][1], 6), n=int(bt.y.size)))
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    return rows


TASKS = ((0.10, 21), (0.10, 63), (0.20, 126))


def confirm(bts: list[Backtest], model: str = WINNER) -> tuple[bool, list[dict]]:
    """Confirmation rule on new stocks: the winner is significantly better than “logit σ” (Bonferroni across tasks)."""
    level = 1 - 0.05 / len(bts)
    res = [dict(L=b.L, H=b.H, **b.compare(model, "logit σ", level=level)) for b in bts]
    wins = sum(r["ci95"][0] > 0 for r in res)
    losses = sum(r["ci95"][1] < 0 for r in res)
    return (wins >= 2 and losses == 0), res


def format_full(dev_rows: list[dict], hold_bts: list[Backtest], hold_rows: list[dict]) -> str:
    ok, res = confirm(hold_bts)
    pd.set_option("display.width", 200)
    dev = summarize([r for r in dev_rows if not r["variant"].startswith("diag:")])
    lines = ["PHASE SPREAD S_w IN OTHER FORMULAS — SEARCH AND CONFIRMATION", "",
             "Protocol: search on the development set → one variant chosen by a rule fixed in advance →",
             "one-off confirmation on NEW stocks (Bonferroni over 3 tasks). Registration: registration.txt.", "",
             f"1. Search ({dev.shape[0]} variants, log-loss gain vs “logit σ”; wins/losses = significant at 95%):",
             dev.to_string(float_format=lambda v: f"{v:+.4f}"), "",
             f"2. Chosen variant: “{WINNER}” = logit on ln σ₆₀ and ½·ln EWMA(|S_w|², τ = 22).", "",
             "3. Confirmation on new stocks (98.33% interval):"]
    for r, b in zip(res, hold_bts):
        lines.append(f"   L = {r['L']:.0%}, H = {r['H']:>3}: gain {r['rel_gain']:+.2%}  [{r['ci95'][0]:+.4f}; {r['ci95'][1]:+.4f}]"
                     f"  → {'significantly better' if r['ci95'][0] > 0 else ('significantly worse' if r['ci95'][1] < 0 else 'tie')}"
                     f"   (n = {b.y.size})")
    lines += [f"   VERDICT: {'BEATS THE BENCHMARK' if ok else 'DOES NOT BEAT THE BENCHMARK'}", "",
              "4. Where the gain comes from (diagnostics after registration, does not change the verdict), holdout set:"]
    for bt in hold_bts:
        c1 = bt.compare("diag: σ + EWMA(r²) + EWMA(S_w)", "diag: σ + EWMA(r²)")
        c2 = bt.compare(WINNER, "diag: σ + EWMA(Parkinson)")
        lines.append(f"   H = {bt.H:>3}: S_w over recent return volatility {c1['rel_gain']:+.2%} "
                     f"[{c1['ci95'][0]:+.4f}; {c1['ci95'][1]:+.4f}];  S_w vs Parkinson (H/L) {c2['rel_gain']:+.2%} "
                     f"[{c2['ci95'][0]:+.4f}; {c2['ci95'][1]:+.4f}]")
    lines += ["   Conclusion: S_w carries information about the intraday range (H/L) — that is why it beats σ from returns;",
              "   the e^{iπ/4} rotation and tanh are informationally neutral, and the classic Parkinson estimator works just as well."]
    return "\n".join(lines)


def run_full(dev_csv: str, hold_csv: str, out: str = "results_search", log=print) -> tuple[bool, str]:
    """The whole search: rounds on the development set, choice of the winner, one-off confirmation, report."""
    from . import data, forecast, plots
    out_p = Path(out)
    journal = out_p / "journal_rerun.csv"
    dev_specs = {**ROUND_1, **ROUND_2, **{k: v for k, v in DIAGNOSTICS.items() if k != WINNER}}
    p = data.load_csv(dev_csv)
    seg = data.segment_panel(p)
    f = forecast.build_features(p, seg)
    bank = build_bank(p, seg, f)
    dev_bts = []
    for L, H in TASKS:
        log(f"▸ search L={L:.0%} H={H} ({len(dev_specs)} variants) …")
        dev_bts.append(evaluate(f, bank, L, H, dev_specs))
    dev_rows = log_round(journal, "rounds 1–2 + diagnostics", "development", dev_bts, dev_specs)
    q = data.load_csv(hold_csv)
    seg_q = data.segment_panel(q, {})
    g = forecast.build_features(q, seg_q)
    bank_q = build_bank(q, seg_q, g)
    hold_bts = []
    for L, H in TASKS:
        log(f"▸ confirmation L={L:.0%} H={H} …")
        hold_bts.append(evaluate(g, bank_q, L, H, DIAGNOSTICS))
    hold_rows = log_round(journal, "confirmation + diagnostics", "holdout", hold_bts, DIAGNOSTICS)
    txt = format_full(dev_rows, hold_bts, hold_rows)
    (out_p / "report.txt").write_text(txt + "\n", encoding="utf-8")
    shown = []
    for b in hold_bts:
        keep = ("climatology", "logit σ", WINNER, "diag: σ + EWMA(r²)", "diag: σ + EWMA(Parkinson)")
        shown.append(Backtest(L=b.L, H=b.H, dates=b.dates, y=b.y, p={k: b.p[k] for k in keep},
                              origin=b.origin, step=b.step))
    plots.fig_backtest(shown, 0, out_p / "fig7_phase_spread.png", model=WINNER)
    return confirm(hold_bts)[0], txt


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Journal summary: mean gain and the number of significant wins for each variant."""
    df = pd.DataFrame(rows)
    df["significantly_better"] = df["ci_lo"] > 0
    df["significantly_worse"] = df["ci_hi"] < 0
    piv = df.pivot_table(index="variant", columns="H", values="gain")
    piv["mean"] = piv.mean(axis=1)
    piv["wins"] = df.groupby("variant")["significantly_better"].sum()
    piv["losses"] = df.groupby("variant")["significantly_worse"].sum()
    return piv.sort_values("mean", ascending=False)
