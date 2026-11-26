"""Search under a protocol: does the phase spread with a *measured* phase beat the volatility benchmarks?

The variants (rounds F1–F3) are defined in `ROUNDS` and evaluated on two disjoint development sets.
Rule from `results_phase/protocol.txt`: a variant goes on to confirmation if, against “HAR-RV with range”, it is
significantly better in both sets in at least 2 tasks and nowhere significantly worse.

Note: this file is covered by the code-sum check of the registration (`results_phase_confirmation/`) — a change
to the code (not to docstrings) invalidates that check.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import phase, robustness
from .data import Panel, Segmentation
from .forecast import Backtest, Features
from .search import TASKS, WINNER, Bank, build_bank, evaluate, pairs_full

Array = NDArray[np.float64]

HAR = "HAR-RV with range"
BEST_NAME = "best simple volatility"
HAR_TR = "HAR-TR (control)"
SIGMA = "logit σ"
BEST = robustness.BEST
HAR_COLS = robustness.SPECS[HAR][1]
MODULI = ("ln_sigma60", "ln_A_h1", "ln_A_h5", "ln_A_h22")
CYCLE = ("cycle_re", "cycle_im")

ROUNDS: dict[str, dict[str, tuple[str, ...]]] = {
    "F1 — phases added to “best simple volatility”": {
        "best + CS angle (τ=22)": BEST + ("phase_cs_22",),
        "best + CS angle (τ=66)": BEST + ("phase_cs_66",),
        "best + scale angle n=5, 22": BEST + ("phase_n5_22", "phase_n22_22"),
        "best + half-turns": BEST + ("half_turns_22",),
        "best + Morlet cycle": BEST + CYCLE,
        "best + season (8 q.)": BEST + ("season_fwd_q8", "season_back_q8"),
        "best + season (4 q.)": BEST + ("season_fwd_q4", "season_back_q4"),
        "best + Morlet cycle + season (8 q.)": BEST + CYCLE + ("season_fwd_q8", "season_back_q8"),
        "σ + modulus + CS angle": ("ln_sigma60", "ln_A_22", "phase_cs_22"),
        "σ + modulus + Morlet cycle": ("ln_sigma60", "ln_A_22") + CYCLE,
        "σ + modulus + season (8 q.)": ("ln_sigma60", "ln_A_22", "season_fwd_q8", "season_back_q8"),
    },
    "F2 — HAR on the modulus |Z| and phases added to HAR-RV": {
        "HAR(|Z|)": MODULI,
        "HAR(|Z|) + angle (τ=66)": MODULI + ("phase_raw_66",),
        "HAR(|Z|) + corrected angle (τ=66)": MODULI + ("phase_cs_66",),
        "HAR(|Z|) + cycle": MODULI + CYCLE,
        "HAR(|Z|) + angle + cycle": MODULI + ("phase_raw_66",) + CYCLE,
        "HAR-RV + angle (τ=66)": HAR_COLS + ("phase_raw_66",),
        "HAR-RV + cycle": HAR_COLS + CYCLE,
        "HAR-RV + angle + cycle": HAR_COLS + ("phase_raw_66",) + CYCLE,
        HAR_TR: ("ln_sigma60", "ln_tr_1", "ln_tr_5", "ln_tr_22"),
    },
    "F3 — directional phase and seasonal index on HAR-RV": {
        "HAR-RV + range asymmetry (τ=22)": HAR_COLS + ("phase_asym_22",),
        "HAR-RV + range asymmetry (τ=66)": HAR_COLS + ("phase_asym_66",),
        "HAR-RV + return asymmetry (τ=22)": HAR_COLS + ("phase_semi_22",),
        "HAR-RV + season (4 q.)": HAR_COLS + ("season_fwd_q4", "season_back_q4"),
        "HAR-RV + range asymmetry (τ=22) + cycle": HAR_COLS + ("phase_asym_22",) + CYCLE,
    },
}
AGAINST = (("har", HAR), ("best", BEST_NAME), ("sigma", SIGMA))


def true_range_columns(panel: Panel, segmentation: Segmentation) -> dict[str, Array]:
    """Control HAR benchmark on the true range (range including the previous close) at scales 1, 5, 22."""
    day = pairs_full(segmentation.pair_mask(panel.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        lh, ll, lc = np.log(panel.high), np.log(panel.low), np.log(panel.close)
        prev = np.vstack([np.full((1, lc.shape[1]), np.nan), lc[:-1]])
        tr2 = np.where(day, (np.fmax(lh, prev) - np.fmin(ll, prev)) ** 2 / (4 * np.log(2)), np.nan)
        out = {}
        for w in (1, 5, 22):
            m = pd.DataFrame(tr2).rolling(w, min_periods=max(1, (w + 1) // 2)).mean().to_numpy()
            out[f"ln_tr_{w}"] = 0.5 * np.log(np.where(m > 0, m, np.nan))
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def candidates(rounds: dict[str, dict[str, tuple[str, ...]]] | None = None) -> dict[str, tuple[str, ...]]:
    """Flattens the rounds into a dictionary {variant name: columns}."""
    return {name: cols for group in (ROUNDS if rounds is None else rounds).values() for name, cols in group.items()}


def backtests(panel: Panel, segmentation: Segmentation, f: Features, tasks=TASKS,
              rounds: dict[str, dict[str, tuple[str, ...]]] | None = None, **kw) -> list[Backtest]:
    """Backtests of all variants, benchmarks and the HAR-TR control for a list of tasks."""
    bank = build_bank(panel, segmentation, f)
    extra = phase.phase_columns(panel, segmentation, r=f.r)
    extra.update(true_range_columns(panel, segmentation))
    specs = {k: robustness.SPECS[k] for k in (WINNER, HAR, BEST_NAME)}
    specs.update({k: ("logit", v) for k, v in candidates(rounds).items()})
    out = []
    for L, H in tasks:
        cols = dict(bank.cols)
        cols.update(robustness.vol_columns(panel, segmentation, f, H))
        cols.update(extra)
        out.append(evaluate(f, Bank(cols=cols, S=bank.S), L, H, specs, **kw))
    return out


def rows_of(label: str, bts: list[Backtest], rounds: dict[str, dict[str, tuple[str, ...]]] | None = None) -> list[dict]:
    """Journal rows: relative gain and 95% interval of each variant against the three benchmarks."""
    rows = []
    for round_, group in (ROUNDS if rounds is None else rounds).items():
        for name, cols in group.items():
            for bt in bts:
                r = dict(round=round_.split(" ")[0], set=label, variant=name, L=bt.L, H=bt.H, n=int(bt.y.size), n_features=len(cols))
                for tag, against in AGAINST:
                    c = bt.compare(name, against)
                    r[f"gain_{tag}"] = round(c["rel_gain"], 6)
                    r[f"lo_{tag}"] = round(c["ci95"][0], 7)
                    r[f"hi_{tag}"] = round(c["ci95"][1], 7)
                rows.append(r)
    return rows


def qualifies(df: pd.DataFrame, tag: str = "har") -> pd.DataFrame:
    """Applies the protocol rule against benchmark `tag`; the `passes` column is the verdict."""
    g = df.assign(win=df[f"lo_{tag}"] > 0, loss=df[f"hi_{tag}"] < 0)
    per_set = g.groupby(["variant", "set"]).agg(wins=("win", "sum"), losses=("loss", "sum"), mean=(f"gain_{tag}", "mean"))
    out = per_set.groupby("variant").agg(min_wins=("wins", "min"), losses=("losses", "sum"), mean=("mean", "mean"))
    out["passes"] = (out["min_wins"] >= 2) & (out["losses"] == 0)
    return out.sort_values("mean", ascending=False)


def _acf(x: Array, lag: int) -> float:
    """Autocorrelation at lag `lag` for the whole matrix (finite pairs, common mean)."""
    a, b = x[lag:], x[:-lag]
    m = np.isfinite(a) & np.isfinite(b)
    ca, cb = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((ca * cb).mean() / np.sqrt((ca**2).mean() * (cb**2).mean()))


def diagnostics(panel: Panel, segmentation: Segmentation) -> dict:
    """Diagnostics: polar-identity error, quantiles of the angle φ, strength of the quarterly cycle for several carriers."""
    beta, gamma = phase.cs_vector(panel, segmentation, overnight=True)
    beta_r, gamma_r = phase.cs_vector(panel, segmentation, overnight=False)
    A, phi = phase.polar(beta, gamma)
    alpha = (np.sqrt(beta) - np.sqrt(gamma)) / (np.sqrt(2.0) - 1.0)
    with np.errstate(invalid="ignore"):
        err = float(np.nanmax(np.abs(phase.alpha_from_polar(A, phi) - alpha)))
        sw = np.abs(2.0 * np.tanh(alpha * np.exp(1j * np.pi / 4) / 2.0))
    phi66 = phase.polar_smoothed(beta, gamma, 66)[1]
    carriers = {"modulus |Z| without gap correction": np.sqrt(beta_r + gamma_r), "modulus |Z| with overnight correction": A,
                "|S_w| (constant phase)": sw}
    season = {}
    for name, a in carriers.items():
        x = phase.relative_amplitude(a)
        peak = max(_acf(x, L) for L in (62, 63, 64))
        bg = float(np.median([_acf(x, L) for L in list(range(45, 56)) + list(range(72, 83))]))
        season[name] = (peak, bg)
    x = phase.relative_amplitude(np.sqrt(beta_r + gamma_r))
    idx = np.log(phase.seasonal_index(x, panel.dates, 21, forward=True, quarters=4))
    fut = pd.DataFrame(x).rolling(21, min_periods=15).mean().shift(-21).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = np.log(fut)
    m = np.isfinite(idx) & np.isfinite(lf)
    return dict(identity_error=err, angle_quantiles=np.degrees(np.nanquantile(phi66, [0.05, 0.5, 0.95])),
                seasonality=season, index_correlation=float(np.corrcoef(idx[m], lf[m])[0, 1]))


def _table(df: pd.DataFrame, tag: str, names: list[str]) -> list[str]:
    sets = list(dict.fromkeys(df["set"]))
    hs = sorted(df["H"].unique())
    head = f"   {'variant':<42}" + "".join(f"{f'{z} H={h}':>10}" for z in sets for h in hs) + f"{'mean':>10}"
    lines = [head]
    for name in names:
        d = df[df["variant"] == name]
        cells = []
        for z in sets:
            for h in hs:
                r = d[(d["set"] == z) & (d["H"] == h)].iloc[0]
                mark = "*" if r[f"lo_{tag}"] > 0 else ("!" if r[f"hi_{tag}"] < 0 else " ")
                cells.append(f"{r[f'gain_{tag}'] * 100:+.2f}{mark}")
        lines.append(f"   {name:<42}" + "".join(f"{c:>10}" for c in cells) + f"{d[f'gain_{tag}'].mean() * 100:>+10.2f}")
    return lines


def format_report(rows: list[dict], diag: dict[str, dict], sizes: dict[str, int]) -> tuple[str, pd.DataFrame]:
    """Text report of the search and the qualification table."""
    df = pd.DataFrame(rows)
    q = qualifies(df)
    n_var = df["variant"].nunique() - 1
    lines = ["PHASE SPREAD WITH A MEASURED PHASE — DOES IT BEAT THE BENCHMARKS?", "",
             "Protocol and rules (written down before evaluation): results_phase/protocol.txt; journal of attempts: journal.csv.",
             "Development sets: " + ", ".join(f"{k} = {v} stocks" for k, v in sizes.items()) + ".", "",
             "1. Rebuilding the formula",
             "   Old: S_w = 2·tanh(α·e^{iπ/4}/2) — constant phase, an invertible function of the single series α.",
             "   New: Z = e^{−iπ/4}(√β + i√γ) = A·e^{iφ};  α = −(2 + √2)·A·sin φ  (spread = modulus × sine of the phase).",
             "   The angle π/4 is the diffusion direction (E β = E γ); the phase φ measures the departure from it."]
    for label, d in diag.items():
        k = d["angle_quantiles"]
        lines.append(f"   Set {label}: identity error {d['identity_error']:.1e}; angle φ (τ = 66) 5/50/95%: "
                     f"{k[0]:+.2f}° / {k[1]:+.2f}° / {k[2]:+.2f}°")
    lines += ["", "2. Carrier of the quarterly cycle — autocorrelation of the relative amplitude at 63 sessions (and background):"]
    for label, d in diag.items():
        for name, (peak, bg) in d["seasonality"].items():
            lines.append(f"   {label}: {name:<38} {peak:+.3f}  (background {bg:+.3f}, excess {peak - bg:+.3f})")
    lines.append("   Seasonal index vs relative range over the next 21 sessions — correlation: "
                 + ", ".join(f"{label} {d['index_correlation']:+.2f}" for label, d in diag.items()))
    lines += ["", f"3. Search — number of variants: {n_var} (+ the HAR-TR control benchmark). Relative log-loss gain [%];",
              "   * significantly better, ! significantly worse (95% CI, block bootstrap by date)."]
    for tag, bench_name in AGAINST[:2]:
        for round_, group in ROUNDS.items():
            lines += ["", f"   {round_} — against “{bench_name}”:"] + _table(df, tag, list(group))
    lines += ["", "4. Protocol rule against the strongest benchmark (“HAR-RV with range”):",
              "   a variant goes on to confirmation if significantly better in BOTH sets in ≥ 2 of 3 tasks, nowhere significantly worse.",
              f"   {'variant':<42}{'min. wins':>15}{'losses':>13}{'mean gain':>13}  passes"]
    for name, r in q.iterrows():
        if name == HAR_TR:
            continue
        lines.append(f"   {name:<42}{int(r.min_wins):>15}{int(r.losses):>13}{r['mean'] * 100:>+12.2f}%  {'YES' if r.passes else 'no'}")
    passed = [n for n, r in q.iterrows() if r.passes and n != HAR_TR]
    lines += ["", "5. VERDICT"]
    if passed:
        lines.append("   Going on to confirmation on fresh stocks: " + ", ".join(passed) + ".")
    else:
        lines += ["   NO variant meets the rule. The phase spread with a measured phase does NOT beat the strongest benchmark.",
                  "   Confirmation on fresh stocks was not run — there is nothing to confirm."]
    return "\n".join(lines), q


def run(csv_a: str, csv_b: str, out: str = "results_phase", log=print) -> tuple[bool, str]:
    """Runs the search on sets A and B, writes the report and the re-run journal; returns (whether anything passed, report)."""
    from . import data, forecast

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    rows, diag, sizes = [], {}, {}
    for label, path, events in (("A", csv_a, None), ("B", csv_b, {})):
        p = data.load_csv(path)
        seg = data.segment_panel(p) if events is None else data.segment_panel(p, events)
        f = forecast.build_features(p, seg)
        log(f"▸ set {label}: {p.shape[1]} stocks — {len(candidates())} variants × {len(TASKS)} tasks …")
        rows += rows_of(label, backtests(p, seg, f))
        diag[label] = diagnostics(p, seg)
        sizes[label] = p.shape[1]
    txt, q = format_report(rows, diag, sizes)
    (out_p / "report.txt").write_text(txt + "\n", encoding="utf-8")
    with (out_p / "journal_rerun.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return bool(q.drop(index=HAR_TR, errors="ignore")["passes"].any()), txt
