"""Interfejs wiersza poleceń: `wohler`, `fazowy`, `odpornosc`, `ekonomia`, `faza`, `faza-potwierdz`.

Każda podkomenda wczytuje dane, uruchamia odpowiedni moduł i zapisuje raport do własnego katalogu `wyniki_*`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dane, wohler, wykresy


def _panel(args) -> tuple[dane.Panel, dict]:
    p = dane.load_csv(args.csv)
    events = dict(dane.DEFAULT_EVENTS)
    if args.zdarzenia:
        events.update(dane.load_events(args.zdarzenia))
    print(f"Wczytano {p.shape[1]} spółek × {p.shape[0]} sesji ({p.dates[0].date()} – {p.dates[-1].date()}).")
    return p, events


def _segmentation_report(seg: dane.Segmentation) -> str:
    lines = [f"SEGMENTACJA: {len(seg.segments)} segmentów; błędne odczyty: {len(seg.bad_prints)}; "
             f"cięcia zdarzeń korporacyjnych: {len(seg.event_cuts)}"]
    for t, d in seg.event_cuts:
        lines.append(f"  cięcie {t} @ {d.date()}")
    if seg.candidates:
        lines.append(f"  Skoki ≥ 30% bez odbicia do ręcznej weryfikacji ({len(seg.candidates)}; pierwsze 15):")
        for t, d, r in seg.candidates[:15]:
            lines.append(f"    {t:<6} {d.date()}  {r:+.1%}")
    return "\n".join(lines)


def run_wohler(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel, events = _panel(args)
    seg = dane.segment_panel(panel, events)
    sections = [_segmentation_report(seg)]
    print(sections[0])
    results: dict = {}
    stack = dane.stack_segments(panel, seg)
    print(f"\nKrzywa Wöhlera: progi {args.L}, bootstrap {args.boot}, benchmark GBM {args.gbm} replik …")
    res = wohler.analyze(stack, args.L, args.L_main, n_boot=args.boot, gbm_reps=args.gbm, seed=args.seed)
    txt = wohler.format_report(res)
    print(txt)
    sections.append(txt)
    eps = res.main.episodes
    pd.DataFrame({
        "ticker": panel.tickers[eps.ticker], "segment": eps.segment, "start": eps.start,
        "N": eps.duration, "awaria": eps.failed, "sigma": eps.sigma, "sigma_ex_ante": eps.sigma_ex_ante,
    }).to_csv(out / f"epizody_L{round(100 * res.main.L)}.csv", index=False)
    wykresy.fig_wohler(res, out / "rys1_wohler.png")
    wykresy.fig_threshold(res, out / "rys2_prog.png")
    results["wohler"] = {
        "mu_roczne": res.mu * 252, "sigma_star_dzienna": res.sigma_star,
        "m_ex_ante": res.ex_ante.m if res.ex_ante else None,
        "progi": [{"L": r.L, "m": r.m, "ci95": list(r.ci), "m_gbm_srednia": float(np.nanmean(r.m_gbm)) if r.m_gbm.size else None,
                   "m_gbm_odch": float(np.nanstd(r.m_gbm)) if r.m_gbm.size else None, "awarie": r.n_failures,
                   "epizody": len(r.episodes), "cenzura": r.episodes.censored_fraction} for r in res.rows],
    }

    (out / "raport.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "wyniki.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nGotowe w {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_odpornosc(args) -> int:
    from . import odpornosc, szukanie

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for label, path, events in (("rozwojowy", args.csv, None), ("potwierdzający (nowe spółki)", args.potwierdz, {})):
        p = dane.load_csv(path)
        seg = dane.segment_panel(p, events)
        f = prognoza_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} spółek …")
        sets[label] = odpornosc.run_tasks(p, seg, f, szukanie.TASKS)
    txt = odpornosc.format_report(sets)
    print("\n" + txt)
    (out / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    years = {f"{lab} H={bt.H}": odpornosc.robustness(bt)["po_latach"] for lab, bts in sets.items() for bt in bts}
    pd.DataFrame(years).to_csv(out / "zysk_po_latach.csv")
    print(f"\nWyniki → {out.resolve()}")
    return 0


def run_ekonomia(args) -> int:
    from . import ekonomia, odpornosc, szukanie

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for label, path, events in (("rozwojowy", args.csv, None), ("potwierdzający (nowe spółki)", args.potwierdz, {})):
        p = dane.load_csv(path)
        seg = dane.segment_panel(p, events)
        f = prognoza_features(p, seg)
        print(f"▸ {label}: {p.shape[1]} spółek — prognozy walk-forward …", flush=True)
        bts = odpornosc.run_tasks(p, seg, f, szukanie.TASKS)
        sets[label] = [ekonomia.evaluate_rules(bt, f) for bt in bts]
    txt, verdicts = ekonomia.format_report(sets)
    print("\n" + txt)
    (out / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    (out / "wyniki.json").write_text(json.dumps(ekonomia.to_json(sets, verdicts), indent=2, ensure_ascii=False,
                                                default=str), encoding="utf-8")
    pd.concat({f"{lab} L={r.L:.0%} H={r.H}": r.table for lab, rs in sets.items() for r in rs}).to_csv(out / "tabela.csv")
    print(f"\nWyniki → {out.resolve()}")
    return 0


def run_faza(args) -> int:
    from . import szukanie_fazy

    ok, txt = szukanie_fazy.run(args.csv, args.csv2, args.out)
    print("\n" + txt)
    print(f"\nWyniki → {Path(args.out).resolve()}")
    return 0


def run_faza_potwierdz(args) -> int:
    from . import potwierdzenie_fazy

    werdykt, txt = potwierdzenie_fazy.run(args.csv, args.kandydaci, args.out, force=args.wymus)
    print("\n" + txt)
    print(f"\nWyniki → {Path(args.out).resolve()}")
    return 0


def prognoza_features(p, seg):
    from . import prognoza
    return prognoza.build_features(p, seg)


def run_fazowy(args) -> int:
    from . import szukanie

    ok, txt = szukanie.run_full(args.csv, args.potwierdz, args.out)
    print("\n" + txt)
    print(f"\nWyniki → {Path(args.out).resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parsuje argumenty i uruchamia wybraną podkomendę; zwraca kod wyjścia procesu."""
    ap = argparse.ArgumentParser(prog="python -m zmeczenie")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fz = sub.add_parser("fazowy", help="spread fazowy w innych wzorach: szukanie + potwierdzenie na nowych spółkach")
    fz.add_argument("--csv", required=True, help="spółki rozwojowe (np. dane_rynkowe/sp_large.csv)")
    fz.add_argument("--potwierdz", required=True, help="NOWE spółki (np. dane_rynkowe/sp_holdout.csv)")
    fz.add_argument("--out", default="wyniki_szukanie")
    fz.set_defaults(func=run_fazowy, cmd="fazowy")
    od = sub.add_parser("odpornosc", help="odporność wyniku: bootstrap po datach, kryzysy, mocniejsze benchmarki zmienności")
    od.add_argument("--csv", required=True)
    od.add_argument("--potwierdz", required=True)
    od.add_argument("--out", default="wyniki_odpornosc")
    od.set_defaults(func=run_odpornosc, cmd="odpornosc")
    fa = sub.add_parser("faza", help="spread fazowy z fazą MIERZONĄ (postać biegunowa, cykl kwartalny) vs najmocniejszy benchmark")
    fa.add_argument("--csv", required=True, help="zbiór rozwojowy A (np. dane_rynkowe/sp_large.csv)")
    fa.add_argument("--csv2", required=True, help="zbiór rozwojowy B (np. dane_rynkowe/sp_holdout.csv)")
    fa.add_argument("--out", default="wyniki_faza")
    fa.set_defaults(func=run_faza, cmd="faza")
    fp = sub.add_parser("faza-potwierdz", help="jednorazowe potwierdzenie cyklu kwartalnego na świeżych spółkach "
                        "(rejestracja w wyniki_faza_potwierdzenie/)")
    fp.add_argument("--csv", required=True, help="świeże spółki, np. dane_rynkowe/sp_swieze.csv (pobierz_dane.py --zestaw swiezy)")
    fp.add_argument("--kandydaci", default="wyniki_faza_potwierdzenie/kandydaci.csv")
    fp.add_argument("--out", default="wyniki_faza_potwierdzenie")
    fp.add_argument("--wymus", action="store_true", help="uruchom mimo niezgodnych sum kodu z rejestracją")
    fp.set_defaults(func=run_faza_potwierdz, cmd="faza-potwierdz")
    ek = sub.add_parser("ekonomia", help="znaczenie ekonomiczne: prosta reguła ograniczania ryzyka (rejestracja w wyniki_ekonomia/)")
    ek.add_argument("--csv", required=True)
    ek.add_argument("--potwierdz", required=True)
    ek.add_argument("--out", default="wyniki_ekonomia")
    ek.set_defaults(func=run_ekonomia, cmd="ekonomia")
    w = sub.add_parser("wohler", help="krzywa Wöhlera, skan progu L, benchmark GBM")
    w.add_argument("--csv", required=True, help="długi CSV: date, open, high, low, close, Name/ticker")
    w.add_argument("--zdarzenia", help="CSV ticker,date z dodatkowymi zdarzeniami korporacyjnymi")
    w.add_argument("--out", default="wyniki_wohler")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--L", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30], help="progi obsunięcia")
    w.add_argument("--L-main", type=float, default=0.20, dest="L_main")
    w.add_argument("--boot", type=int, default=400, help="repliki bootstrapu po spółkach")
    w.add_argument("--gbm", type=int, default=20, help="repliki benchmarku GBM")
    w.set_defaults(func=run_wohler, cmd="wohler")
    args = ap.parse_args(argv)
    return args.func(args)
