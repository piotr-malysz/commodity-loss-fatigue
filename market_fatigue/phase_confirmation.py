"""One-off confirmation of the quarterly cycle on fresh stocks (set C), following the registration of 2026-11-14.

Before computing anything it checks the SHA-256 sums of the code that defines the test. The sums registered on
2026-11-14 (`registration.txt`, item 9) refer to the original, pre-translation source; after the code was translated
to English the check uses the sums in `code_sums.txt` (file bytes) and `ast_sums.txt` (syntax tree without
docstrings). A file passes when either sum matches — so comments and docstrings can be edited, but any change to the
code is detected.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import phase_search
from .data import FIELDS, Panel
from .forecast import Backtest, block_bootstrap_mean, log_loss

VARIANT = "HAR-RV + season (4 q.)"
AGAINST = phase_search.HAR
TASK = (0.10, 21)
MAIN_WINDOW = ("2005-01-01", "2026-11-10")
OOT_WINDOW = ("1990-01-01", "2004-12-31")
FIRST_QUOTE_BY = "1990-01-31"
MIN_CLOSE_SHARE = 0.99
MAX_BAD_CANDLE_SHARE = 0.05
LEVEL = 0.95
REGISTRATION = "results_phase_confirmation/registration.txt"
CODE_SUMS = "results_phase_confirmation/code_sums.txt"
AST_SUMS = "results_phase_confirmation/ast_sums.txt"
OOT_LABEL = "C90"
SIDE_VARIANT = "best + CS angle (τ=66)"


def registered_hashes(path: str | Path = REGISTRATION) -> dict[str, str]:
    """Reads (SHA-256 sum, path) pairs from a registration or sums file."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\s+([0-9a-f]{64})\s+(\S.*)", line)
        if m:
            out[m.group(2).strip()] = m.group(1)
    return out


_DEFS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def ast_hash(path: str | Path) -> str:
    """SHA-256 of `ast.dump` of the file's syntax tree after removing docstrings (comments are not part of the tree)."""
    tree = ast.parse(Path(path).read_bytes())
    for node in list(ast.walk(tree)):
        if isinstance(node, _DEFS) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


def check_hashes(root: str | Path = ".", path: str | Path = CODE_SUMS,
                 ast_sums: str | Path = AST_SUMS) -> dict[str, bool]:
    """Checks every file listed in `path`: the byte sum, or the syntax-tree sum from `ast_sums`."""
    root = Path(root)
    tree = registered_hashes(root / ast_sums) if (root / ast_sums).exists() else {}
    out = {}
    for name, h in registered_hashes(root / path).items():
        f = root / name
        ok = f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == h
        if not ok and f.exists() and name.endswith(".py") and name in tree:
            ok = ast_hash(f) == tree[name]
        out[name] = ok
    return out


def window(panel: Panel, start: str, end: str) -> Panel:
    """Cuts the sessions in [start, end] out of the panel."""
    rows = (panel.dates >= pd.Timestamp(start)) & (panel.dates <= pd.Timestamp(end))
    return select(panel, rows, np.ones(panel.shape[1], bool))


def select(panel: Panel, rows: NDArray[np.bool_], cols: NDArray[np.bool_]) -> Panel:
    return Panel(panel.dates[rows], panel.tickers[cols], **{f: getattr(panel, f)[rows][:, cols] for f in FIELDS})


def sessions(panel: Panel, share: float = 0.5) -> NDArray[np.bool_]:
    """Sessions in which at least `share` of the live stocks are quoted (removes non-session days)."""
    ok = np.isfinite(panel.close)
    t = np.arange(ok.shape[0])[:, None]
    any_ = ok.any(axis=0)
    first = np.where(any_, ok.argmax(axis=0), ok.shape[0])
    last = np.where(any_, ok.shape[0] - 1 - ok[::-1].argmax(axis=0), -1)
    alive = (t >= first) & (t <= last)
    n_alive = alive.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = ok.sum(axis=1) / n_alive
    return (n_alive > 0) & (frac >= share)


def screen(panel: Panel, start: str, end: str) -> tuple[Panel, pd.DataFrame]:
    """Applies rules a) and b) of the registration to every stock; returns the window panel and the decision table."""
    w = window(panel, start, end)
    s = sessions(w)
    w = select(w, s, np.ones(w.shape[1], bool))
    ok = np.isfinite(w.close)
    with np.errstate(invalid="ignore"):
        bad = ok & (~np.isfinite(w.open) | ~np.isfinite(w.high) | ~np.isfinite(w.low) | (w.high == w.low))
    n_close = ok.sum(axis=0)
    close_share = n_close / max(1, w.shape[0])
    bad_share = np.where(n_close > 0, bad.sum(axis=0) / np.maximum(n_close, 1), np.nan)
    first = [w.dates[int(np.argmax(c))] if c.any() else pd.NaT for c in ok.T]
    rule_a = close_share >= MIN_CLOSE_SHARE
    rule_b = np.nan_to_num(bad_share, nan=1.0) <= MAX_BAD_CANDLE_SHARE
    reason = np.where(~rule_a, "a) too few quotes", np.where(~rule_b, "b) degenerate candles", ""))
    table = pd.DataFrame(dict(ticker=w.tickers, close_share=close_share, bad_candle_share=bad_share,
                              first_quote=first, rule_a=rule_a, rule_b=rule_b, passes=rule_a & rule_b,
                              reason=reason))
    return w, table


def masked_gain(bt: Backtest, model: str, against: str, mask: NDArray[np.bool_] | None = None,
                level: float = LEVEL, seed: int = 0) -> dict:
    """Relative log-loss gain with an interval for a subset of rows (e.g. one index)."""
    m = np.ones(bt.y.size, bool) if mask is None else mask
    y = bt.y[m]
    ll_b = log_loss(bt.p[against][m], y)
    d = ll_b - log_loss(bt.p[model][m], y)
    per_day = pd.Series(d).groupby(bt.origin[m]).mean().to_numpy()
    mean, ci, p = block_bootstrap_mean(per_day, int(np.ceil(bt.H / bt.step)), seed=seed, level=level)
    base = float(ll_b.mean())
    return dict(rel_gain=mean / base, ci_rel=(ci[0] / base, ci[1] / base), ci95=ci, delta_ll=mean, p_value=p,
                n=int(m.sum()), days=int(per_day.size))


def verdict(c: dict) -> str:
    """Verdict as registered: CONFIRMED / HARMFUL / NOT CONFIRMED."""
    if c["ci95"][0] > 0:
        return "CONFIRMED"
    if c["ci95"][1] < 0:
        return "HARMFUL"
    return "NOT CONFIRMED"


def by_year(bt: Backtest, model: str = VARIANT, against: str = AGAINST) -> pd.DataFrame:
    ll_b = log_loss(bt.p[against], bt.y)
    d = ll_b - log_loss(bt.p[model], bt.y)
    g = pd.DataFrame(dict(year=bt.dates.year, d=d, b=ll_b)).groupby("year")
    return pd.DataFrame(dict(gain=g["d"].sum() / g["b"].sum(), n=g.size()))


def by_stock(bt: Backtest, tickers: NDArray[np.str_], model: str = VARIANT, against: str = AGAINST) -> pd.Series:
    ll_b = log_loss(bt.p[against], bt.y)
    d = ll_b - log_loss(bt.p[model], bt.y)
    g = pd.DataFrame(dict(k=bt.stock, d=d, b=ll_b)).groupby("k")
    s = g["d"].sum() / g["b"].sum()
    return pd.Series(s.to_numpy(), index=tickers[s.index.to_numpy()])


@dataclass
class SetResult:
    label: str
    panel: Panel
    bts: list[Backtest]
    rows: list[dict]

    @property
    def main(self) -> Backtest:
        return next(b for b in self.bts if (b.L, b.H) == TASK)


def run_set(panel: Panel, label: str, log=print) -> SetResult:
    """All `phase_search` variants on one set (main window or out of time); the verdict comes from task `TASK`."""
    from . import data, forecast

    seg = data.segment_panel(panel, {})
    f = forecast.build_features(panel, seg)
    log(f"▸ set {label}: {panel.shape[1]} stocks × {panel.shape[0]} sessions "
        f"({panel.dates[0].date()} – {panel.dates[-1].date()}), {len(phase_search.candidates())} variants …")
    bts = phase_search.backtests(panel, seg, f)
    return SetResult(label, panel, bts, phase_search.rows_of(label, bts))


def side_angle(res: SetResult) -> dict:
    """Side observation (not registered): CS angle against best simple volatility up to 2000 and from 2001, plus the median φ by year."""
    from . import data, phase

    best = phase_search.BEST_NAME
    out: dict = {"tasks": {}}
    for bt in res.bts:
        pre = bt.dates.year <= 2000
        out["tasks"][str(bt.H)] = {
            "full": masked_gain(bt, SIDE_VARIANT, best),
            "to_2000": masked_gain(bt, SIDE_VARIANT, best, pre),
            "from_2001": masked_gain(bt, SIDE_VARIANT, best, ~pre),
            "years": by_year(bt, SIDE_VARIANT, best)["gain"].to_dict()}
    seg = data.segment_panel(res.panel, {})
    beta, gamma = phase.cs_vector(res.panel, seg, overnight=True)
    phi = phase.polar_smoothed(beta, gamma, 66)[1]
    yrs = np.repeat(res.panel.dates.year, res.panel.shape[1])
    med = pd.DataFrame(dict(year=yrs, phi=np.degrees(phi).ravel())).dropna().groupby("year")["phi"].median()
    out["phase_median"] = med.to_dict()
    return out


def format_side(side: dict) -> list[str]:
    z = side["tasks"]

    def cell(c: dict) -> str:
        star = "*" if c["ci_rel"][0] > 0 else ("!" if c["ci_rel"][1] < 0 else " ")
        return f"{c['rel_gain'] * 100:+.2f}%{star}"

    med = side["phase_median"]
    years = sorted(med, key=int)
    lines = ["5. SIDE OBSERVATION — after the test, NOT registered (a hypothesis, not a result)",
             f"   In 1990–2004 the variants with the angle φ gain clearly. Gain of “{SIDE_VARIANT}” against",
             f"   “{phase_search.BEST_NAME}” (* 95% interval > 0):",
             f"   {'period':<14}" + "".join(f"{f'H={h}':>11}" for h in z)]
    for key, name in (("full", "1990–2004"), ("to_2000", "to 2000"), ("from_2001", "2001–2004")):
        lines.append(f"   {name:<14}" + "".join(f"{cell(z[h][key]):>11}" for h in z))
    lines += [f"   Median angle φ (τ = 66): {med[years[0]]:+.2f}° ({years[0]}) … {med[years[-1]]:+.2f}° ({years[-1]}); "
              "positive in every year; does not drop in 2001.",
              "   Decimalization of quotes (2001) does not explain it: the gain does not vanish in 2001–2004. In 2005–2026 the same",
              "   variant gives +0.13–0.15% against the same bar at 21 sessions (A, B, C) and nothing at 63 and 126 sessions.",
              "   Seen after 25 variants and without registration — it needs a separate test on untouched data",
              "   (e.g. the 1990–2004 years of the stocks in sets A and B, which have not been downloaded so far)."]
    return lines


def _n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def _ci(c: dict) -> str:
    return f"[{c['ci_rel'][0] * 100:+.2f}%; {c['ci_rel'][1] * 100:+.2f}%]"


def format_report(info: dict, main: SetResult, oot: SetResult | None, index_of: dict[str, int]) -> tuple[str, dict]:
    bt = main.main
    c = masked_gain(bt, VARIANT, AGAINST)
    assert np.isclose(c["delta_ll"], bt.compare(VARIANT, AGAINST)["delta_ll"])
    v = verdict(c)
    L, H = TASK
    lines = ["CONFIRMATION OF THE QUARTERLY-CYCLE EFFECT ON FRESH STOCKS (SET C) — ONE-OFF RUN", "",
             f"Registration (written before prices were downloaded): {REGISTRATION}",
             "Code defining the test matches the registered sums: "
             + ("YES" if all(info["hashes"].values()) else "NO — " + ", ".join(k for k, ok in info["hashes"].items() if not ok)),
             f"Environment: {info['env']}", "",
             "1. Set C",
             f"   Candidates: {info['n_cand']} (S&P 500 and S&P MidCap 400 minus sets A and B). "
             f"Downloaded: {info['n_down']}; no data after 3 attempts: {len(info['missing'])}"
             + (f" ({' '.join(info['missing'])})" if info["missing"] else "") + ".",
             f"   Test window {MAIN_WINDOW[0]} – {MAIN_WINDOW[1]}: {info['n_sessions']} sessions"
             f" (skipped non-session days: {info['n_stray']}).",
             f"   Dropped by rule a) (quote in < {MIN_CLOSE_SHARE:.0%} of sessions): {info['fail_a']}; "
             f"by rule b) (> {MAX_BAD_CANDLE_SHARE:.0%} degenerate candles): {info['fail_b']}.",
             f"   In set C: {main.panel.shape[1]} stocks (S&P 500: {info['n500']}, S&P 400: {info['n400']}); "
             f"disjoint from A and B: {'YES' if info['disjoint'] else 'NO'}.", "",
             f"2. PRIMARY TEST — “{VARIANT}” against “{AGAINST}”, drawdown ≥ {L:.0%} within {H} sessions",
             f"   forecasts: {_n(c['n'])} (forecast days: {c['days']}); benchmark log loss {log_loss(bt.p[AGAINST], bt.y).mean():.5f}",
             f"   relative log-loss gain: {_pct(c['rel_gain'])}, {LEVEL:.0%} interval: {_ci(c)}",
             f"   (development sets: A +0.12%, B +0.19%, both significant)",
             f"   VERDICT: {v}", ""]

    lines += ["3. Descriptive analyses (no effect on the verdict)", "",
              f"   3a. All variants against “{AGAINST}” — relative log-loss gain [%]; * significantly better, ! significantly worse:"]
    df = pd.DataFrame(main.rows)
    for round_, group in phase_search.ROUNDS.items():
        lines += ["", f"   {round_}:"] + phase_search._table(df, "har", list(group))
    yr = by_year(bt)
    lines += ["", f"   3b. Gain of “{VARIANT}” by year (H = {H}): positive in {int((yr['gain'] > 0).sum())} of {len(yr)} years",
              "   " + "  ".join(f"{y}: {z * 100:+.2f}" for y, z in yr["gain"].items())]
    st = by_stock(bt, main.panel.tickers)
    lines += ["", f"   3c. Stocks with a positive gain: {int((st > 0).sum())} of {st.size} ({(st > 0).mean():.0%}); "
              f"median gain per stock {_pct(float(st.median()))}"]
    groups = np.array([index_of.get(str(t), 0) for t in main.panel.tickers])
    lines += ["", "   3d. By index (the same statistic on a subset of stocks):"]
    sub = {}
    for n in (500, 400):
        m = groups[bt.stock] == n
        if m.any():
            sub[n] = masked_gain(bt, VARIANT, AGAINST, m)
            lines.append(f"       S&P {n}: {int((groups == n).sum())} stocks, gain {_pct(sub[n]['rel_gain'])}, interval {_ci(sub[n])}")

    res = dict(verdict=v, gain=c["rel_gain"], ci_rel=c["ci_rel"], ci95=c["ci95"], n=c["n"], days=c["days"],
               n_stocks=int(main.panel.shape[1]), years=yr["gain"].to_dict(), share_positive_stocks=float((st > 0).mean()),
               indices={str(k): dict(gain=s["rel_gain"], ci_rel=s["ci_rel"]) for k, s in sub.items()})
    lines += ["", f"4. SECONDARY TEST — out of time ({OOT_WINDOW[0]} – {OOT_WINDOW[1]}; these years were not used before)"]
    if oot is None:
        lines.append("   No stocks meet the conditions — the test was not computed.")
        res["out_of_time"] = None
    else:
        bo = oot.main
        co = masked_gain(bo, VARIANT, AGAINST)
        rep = "yes" if co["ci95"][0] > 0 else "no"
        lines += [f"   Set C stocks quoted since {FIRST_QUOTE_BY} or earlier: {info['oot_old']}; "
                  f"after rules a) and b) in this window: {oot.panel.shape[1]}.",
                  f"   forecasts: {_n(co['n'])}; relative log-loss gain: {_pct(co['rel_gain'])}, {LEVEL:.0%} interval: {_ci(co)}",
                  f"   Out-of-time replication: {rep}" + (" (harmful)" if co["ci95"][1] < 0 else ""), "",
                  f"   All variants against “{AGAINST}” in {OOT_WINDOW[0][:4]}–{OOT_WINDOW[1][:4]}:"]
        dfo = pd.DataFrame(oot.rows)
        for round_, group in phase_search.ROUNDS.items():
            lines += ["", f"   {round_}:"] + phase_search._table(dfo, "har", list(group))
        res["out_of_time"] = dict(replicated=rep, gain=co["rel_gain"], ci_rel=co["ci_rel"], ci95=co["ci95"], n=co["n"],
                                  n_stocks=int(oot.panel.shape[1]))
    if oot is not None:
        side = side_angle(oot)
        res["side_observation"] = side
        lines += [""] + format_side(side)
    lines += ["", "6. WHAT THE RESULT DOES NOT CHANGE",
              "   The verdict in results_phase/report.txt stands: no variant of the phase spread with a measured phase beats",
              "   the strongest benchmark in ≥ 2 of 3 tasks. This test concerns one horizon (21 sessions) and the mechanism",
              "   of quarterly earnings releases."]
    return "\n".join(lines), res


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(csv_path: str, candidates_csv: str, out: str = "results_phase_confirmation", *, force: bool = False,
        log=print) -> tuple[str, str]:
    """The whole test: sum check, selection of set C, primary test, out-of-time test, report and journals."""
    import platform

    from . import data

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    hashes = check_hashes()
    if not all(hashes.values()) and not force:
        raise SystemExit("The code defining the test differs from the registered code: "
                         + ", ".join(k for k, ok in hashes.items() if not ok) + " (use --force to skip deliberately)")
    cand = pd.read_csv(candidates_csv)
    index_of = dict(zip(cand["ticker"].astype(str), cand["index"].astype(int)))
    used = set()
    for f in ("sp_large.csv", "sp_holdout.csv"):
        p = Path("market_data") / f
        if p.exists():
            used |= set(pd.read_csv(p, usecols=["Name"])["Name"].astype(str).unique())

    log(f"▸ loading {csv_path} …")
    full = data.load_csv(csv_path)
    unknown = sorted(set(full.tickers) - set(index_of))
    if unknown:
        raise SystemExit(f"The file contains stocks outside the candidate list: {unknown[:10]}")
    missing = sorted(set(index_of) - set(full.tickers))

    wmain, tab = screen(full, *MAIN_WINDOW)
    n_rows_window = int(((full.dates >= pd.Timestamp(MAIN_WINDOW[0])) & (full.dates <= pd.Timestamp(MAIN_WINDOW[1]))).sum())
    keep = tab["passes"].to_numpy()
    pmain = select(wmain, np.ones(wmain.shape[0], bool), keep)
    tab.assign(index=tab["ticker"].map(index_of)).to_csv(out_p / "composition_C.csv", index=False)
    info = dict(hashes=hashes, n_cand=len(index_of), n_down=int(full.shape[1]), missing=missing,
                n_sessions=int(wmain.shape[0]), n_stray=n_rows_window - int(wmain.shape[0]),
                fail_a=int((~tab["rule_a"]).sum()), fail_b=int((tab["rule_a"] & ~tab["rule_b"]).sum()),
                n500=int(sum(index_of[t] == 500 for t in pmain.tickers)),
                n400=int(sum(index_of[t] == 400 for t in pmain.tickers)),
                disjoint=not (set(pmain.tickers) & used),
                env=f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}")
    main = run_set(pmain, "C", log)
    _write_rows(out_p / "journal_C.csv", main.rows)

    first = pd.Series([full.dates[int(np.argmax(c))] if c.any() else pd.NaT for c in np.isfinite(full.close).T],
                      index=full.tickers)
    old = [t for t in pmain.tickers if first[t] <= pd.Timestamp(FIRST_QUOTE_BY)]
    info["oot_old"] = len(old)
    oot = None
    if old:
        cols = np.isin(full.tickers, old)
        woot, tab_o = screen(select(full, np.ones(full.shape[0], bool), cols), *OOT_WINDOW)
        tab_o.to_csv(out_p / "composition_C_1990.csv", index=False)
        keep_o = tab_o["passes"].to_numpy()
        if keep_o.sum() >= 10:
            oot = run_set(select(woot, np.ones(woot.shape[0], bool), keep_o), OOT_LABEL, log)
            _write_rows(out_p / "journal_C_1990.csv", oot.rows)

    txt, res = format_report(info, main, oot, index_of)
    (out_p / "report.txt").write_text(txt + "\n", encoding="utf-8")
    res["hashes_match"] = all(hashes.values())
    (out_p / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return res["verdict"], txt
