"""Command-line interface: `wohler`, `wohler-check`, `phase-spread`, `robustness`, `benchmarks`, `engineering`,
`economics`, `phase`, `phase-confirm`, `membership`.

Each subcommand loads the data, runs the corresponding module and writes a report to its own `results_*` folder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, plots, wohler


def _panel(args) -> tuple[data.Panel, dict]:
    p = data.load_csv(args.csv)
    events = dict(data.DEFAULT_EVENTS)
    if args.events:
        events.update(data.load_events(args.events))
    print(f"Loaded {p.shape[1]} stocks × {p.shape[0]} sessions ({p.dates[0].date()} – {p.dates[-1].date()}).")
    return p, events


def _segmentation_report(seg: data.Segmentation) -> str:
    lines = [f"SEGMENTATION: {len(seg.segments)} segments; bad prints: {len(seg.bad_prints)}; "
             f"corporate-event cuts: {len(seg.event_cuts)}"]
    for t, d in seg.event_cuts:
        lines.append(f"  cut {t} @ {d.date()}")
    if seg.candidates:
        lines.append(f"  Jumps ≥ 30% without a rebound, for manual review ({len(seg.candidates)}; first 15):")
        for t, d, r in seg.candidates[:15]:
            lines.append(f"    {t:<6} {d.date()}  {r:+.1%}")
    return "\n".join(lines)


def run_wohler(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel, events = _panel(args)
    seg = data.segment_panel(panel, events)
    sections = [_segmentation_report(seg)]
    print(sections[0])
    results: dict = {}
    stack = data.stack_segments(panel, seg)
    print(f"\nWöhler curve: thresholds {args.L}, bootstrap {args.boot}, GBM benchmark {args.gbm} replications …")
    res = wohler.analyze(stack, args.L, args.L_main, n_boot=args.boot, gbm_reps=args.gbm, seed=args.seed)
    txt = wohler.format_report(res)
    print(txt)
    sections.append(txt)
    eps = res.main.episodes
    pd.DataFrame({
        "ticker": panel.tickers[eps.ticker], "segment": eps.segment, "start": eps.start,
        "N": eps.duration, "failed": eps.failed, "sigma": eps.sigma, "sigma_ex_ante": eps.sigma_ex_ante,
    }).to_csv(out / f"episodes_L{round(100 * res.main.L)}.csv", index=False)
    plots.fig_wohler(res, out / "fig1_wohler.png")
    plots.fig_threshold(res, out / "fig2_threshold.png")
    results["wohler"] = {
        "mu_annual": res.mu * 252, "sigma_star_daily": res.sigma_star,
        "m_ex_ante": res.ex_ante.m if res.ex_ante else None,
        "thresholds": [{"L": r.L, "m": r.m, "ci95": list(r.ci),
                        "m_gbm_mean": float(np.nanmean(r.m_gbm)) if r.m_gbm.size else None,
                        "m_gbm_std": float(np.nanstd(r.m_gbm)) if r.m_gbm.size else None, "failures": r.n_failures,
                        "episodes": len(r.episodes), "censored": r.episodes.censored_fraction} for r in res.rows],
    }

    (out / "report.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_wohler_check(args) -> int:
    from . import survival

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sections = []
    results = {}
    for label, path, events in (("development", args.csv, None), ("holdout (new stocks)", args.holdout, {})):
        if path is None:
            continue
        p = data.load_csv(path)
        ev = dict(data.DEFAULT_EVENTS) if events is None else events
        if args.events:
            ev.update(data.load_events(args.events))
        seg = data.segment_panel(p, ev)
        print(f"▸ {label}: {p.shape[1]} stocks × {p.shape[0]} sessions …", flush=True)
        res = survival.analyze(p, seg, args.L, window=args.window, n_boot=args.boot, block=args.block,
                               n_null=args.null, seed=args.seed)
        txt = f"=== Set: {label} ===\n" + survival.format_report(res)
        print(txt)
        sections.append(txt)
        results[label] = survival.to_json(res)
        survival.fig_check(res, out / f"fig_check_{'dev' if label == 'development' else 'holdout'}.png")
    (out / "report.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_robustness(args) -> int:
    from . import robustness, search

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for label, path, events in (("development", args.csv, None), ("holdout (new stocks)", args.holdout, {})):
        p = data.load_csv(path)
        seg = data.segment_panel(p, events)
        f = forecast_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} stocks …")
        sets[label] = robustness.run_tasks(p, seg, f, search.TASKS)
    txt = robustness.format_report(sets)
    print("\n" + txt)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    years = {f"{lab} H={bt.H}": robustness.robustness(bt)["by_year"] for lab, bts in sets.items() for bt in bts}
    pd.DataFrame(years).to_csv(out / "gain_by_year.csv")
    print(f"\nResults → {out.resolve()}")
    return 0


def run_benchmarks(args) -> int:
    from . import benchmarks

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sets = {}
    for label, path, events in (("development", args.csv, None), ("holdout (new stocks)", args.holdout, {})):
        p = data.load_csv(path)
        seg = data.segment_panel(p, events)
        f = forecast_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} stocks — walk-forward with extra benchmarks …", flush=True)
        sets[label] = benchmarks.run(p, seg, f)
    txt = benchmarks.format_report(sets)
    print("\n" + txt)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    benchmarks.to_frame(sets).to_csv(out / "table.csv", index=False)
    print(f"\nDone in {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_engineering(args) -> int:
    from . import engineering

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sets = {}
    for label, path, events in (("development", args.csv, None), ("holdout (new stocks)", args.holdout, {})):
        p = data.load_csv(path)
        seg = data.segment_panel(p, events)
        f = forecast_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} stocks — rainflow and Miner features …", flush=True)
        sets[label] = engineering.run(p, seg, f)
    txt = engineering.format_report(sets)
    print("\n" + txt)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    engineering.to_frame(sets).to_csv(out / "table.csv", index=False)
    print(f"\nDone in {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_economics(args) -> int:
    from . import economics, robustness, search

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for label, path, events in (("development", args.csv, None), ("holdout (new stocks)", args.holdout, {})):
        p = data.load_csv(path)
        seg = data.segment_panel(p, events)
        f = forecast_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} stocks — walk-forward forecasts …", flush=True)
        bts = robustness.run_tasks(p, seg, f, search.TASKS)
        sets[label] = [economics.evaluate_rules(bt, f) for bt in bts]
    txt, verdicts = economics.format_report(sets)
    print("\n" + txt)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(economics.to_json(sets, verdicts), indent=2, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    pd.concat({f"{lab} L={r.L:.0%} H={r.H}": r.table for lab, rs in sets.items() for r in rs}).to_csv(out / "table.csv")
    print(f"\nResults → {out.resolve()}")
    return 0


def run_phase(args) -> int:
    from . import phase_search

    ok, txt = phase_search.run(args.csv, args.csv2, args.out)
    print("\n" + txt)
    print(f"\nResults → {Path(args.out).resolve()}")
    return 0


def run_phase_confirm(args) -> int:
    from . import phase_confirmation

    verdict, txt = phase_confirmation.run(args.csv, args.candidates, args.out, force=args.force)
    print("\n" + txt)
    print(f"\nResults → {Path(args.out).resolve()}")
    return 0


def forecast_features(p, seg):
    from . import forecast
    return forecast.build_features(p, seg)


def run_phase_spread(args) -> int:
    from . import search

    ok, txt = search.run_full(args.csv, args.holdout, args.out)
    print("\n" + txt)
    print(f"\nResults → {Path(args.out).resolve()}")
    return 0


def run_membership(args) -> int:
    from . import membership

    info = membership.filter_csv(args.csv, args.members, args.out)
    print(f"kept {info['rows_kept']} of {info['rows_in']} rows ({info['share_kept']:.1%}); "
          f"{info['stocks_never_member']} of {info['stocks']} stocks never in the index in the file's period")
    print(f"wrote {args.out}: run any subcommand on it to repeat the analysis on point-in-time constituents")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parses the arguments and runs the chosen subcommand; returns the process exit code."""
    ap = argparse.ArgumentParser(prog="python -m market_fatigue")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("phase-spread", help="phase spread in other formulas: search + confirmation on new stocks")
    ps.add_argument("--csv", required=True, help="development stocks (e.g. market_data/sp_large.csv)")
    ps.add_argument("--holdout", required=True, help="NEW stocks (e.g. market_data/sp_holdout.csv)")
    ps.add_argument("--out", default="results_search")
    ps.set_defaults(func=run_phase_spread, cmd="phase-spread")
    rb = sub.add_parser("robustness", help="robustness of the result: bootstrap by date, crises, stronger volatility benchmarks")
    rb.add_argument("--csv", required=True)
    rb.add_argument("--holdout", required=True)
    rb.add_argument("--out", default="results_robustness")
    rb.set_defaults(func=run_robustness, cmd="robustness")
    ph = sub.add_parser("phase", help="phase spread with a MEASURED phase (polar form, quarterly cycle) vs the strongest benchmark")
    ph.add_argument("--csv", required=True, help="development set A (e.g. market_data/sp_large.csv)")
    ph.add_argument("--csv2", required=True, help="development set B (e.g. market_data/sp_holdout.csv)")
    ph.add_argument("--out", default="results_phase")
    ph.set_defaults(func=run_phase, cmd="phase")
    pc = sub.add_parser("phase-confirm", help="one-off confirmation of the quarterly cycle on fresh stocks "
                        "(registration in results_phase_confirmation/)")
    pc.add_argument("--csv", required=True, help="fresh stocks, e.g. market_data/sp_fresh.csv (download_data.py --set fresh)")
    pc.add_argument("--candidates", default="results_phase_confirmation/candidates.csv")
    pc.add_argument("--out", default="results_phase_confirmation")
    pc.add_argument("--force", action="store_true", help="run even if the code sums do not match the registered ones")
    pc.set_defaults(func=run_phase_confirm, cmd="phase-confirm")
    bm = sub.add_parser("benchmarks", help="extra benchmarks from the literature: per-stock GARCH-t, idiosyncratic "
                        "volatility and beta, parameter-free theory")
    bm.add_argument("--csv", required=True)
    bm.add_argument("--holdout", required=True)
    bm.add_argument("--out", default="results_benchmarks")
    bm.set_defaults(func=run_benchmarks, cmd="benchmarks")
    en = sub.add_parser("engineering", help="bridge-engineering fatigue tools as predictors: rainflow damage-equivalent "
                        "range, rainflow filtering, Miner damage with repair")
    en.add_argument("--csv", required=True)
    en.add_argument("--holdout", required=True)
    en.add_argument("--out", default="results_engineering")
    en.set_defaults(func=run_engineering, cmd="engineering")
    ec = sub.add_parser("economics", help="economic significance: a simple risk-reduction rule (registration in results_economics/)")
    ec.add_argument("--csv", required=True)
    ec.add_argument("--holdout", required=True)
    ec.add_argument("--out", default="results_economics")
    ec.set_defaults(func=run_economics, cmd="economics")
    w = sub.add_parser("wohler", help="Wöhler curve, L threshold scan, GBM benchmark")
    w.add_argument("--csv", required=True, help="long CSV: date, open, high, low, close, Name/ticker")
    w.add_argument("--events", help="CSV ticker,date with additional corporate events")
    w.add_argument("--out", default="results_wohler")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--L", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30], help="drawdown thresholds")
    w.add_argument("--L-main", type=float, default=0.20, dest="L_main")
    w.add_argument("--boot", type=int, default=400, help="bootstrap replications over stocks")
    w.add_argument("--gbm", type=int, default=20, help="GBM benchmark replications")
    w.set_defaults(func=run_wohler, cmd="wohler")
    wc = sub.add_parser("wohler-check", help="Wöhler curve with ex-ante σ, censored AFT, quarter-block bootstrap "
                        "and a test against the drift curve")
    wc.add_argument("--csv", required=True)
    wc.add_argument("--holdout", help="optional second (new-stock) set")
    wc.add_argument("--events", help="CSV ticker,date with additional corporate events")
    wc.add_argument("--out", default="results_wohler_check")
    wc.add_argument("--L", type=float, default=0.20)
    wc.add_argument("--window", type=int, default=250, help="sessions for the ex-ante σ")
    wc.add_argument("--boot", type=int, default=300, help="bootstrap replications per scheme")
    wc.add_argument("--block", type=int, default=2, help="moving block length in calendar quarters")
    wc.add_argument("--null", type=int, default=10, help="replications of each null panel")
    wc.add_argument("--seed", type=int, default=0)
    wc.set_defaults(func=run_wohler_check, cmd="wohler-check")
    mb = sub.add_parser("membership", help="keep each stock only while it was an index member (against survivorship bias)")
    mb.add_argument("--csv", required=True, help="long price CSV to filter")
    mb.add_argument("--members", required=True, help="CSV date,tickers of historical index compositions")
    mb.add_argument("--out", required=True, help="filtered CSV to write")
    mb.set_defaults(func=run_membership, cmd="membership")
    args = ap.parse_args(argv)
    return args.func(args)
