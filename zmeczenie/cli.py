"""Interfejs wiersza poleceń: podkomendy `maszyna`, `fazowy`, `odpornosc`, `ekonomia`, `faza`,
`faza-potwierdz`, `morlet`, `calki` i starsze (`wohler`, `pole`, `portfel`, `wszystko`, `demo`).

Każda podkomenda wczytuje dane, uruchamia odpowiedni moduł i zapisuje raport do własnego katalogu `wyniki_*`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dane, pole, portfel, wohler


def _panel(args) -> tuple[dane.Panel, dict]:
    if args.cmd == "demo" or not args.csv:
        if args.cmd != "demo":
            sys.exit("Podaj --csv (np. all_stocks_5yr.csv z Kaggle) albo użyj polecenia `demo`.")
        print(f"Panel syntetyczny: {args.spolki} spółek × {args.sesje} sesji (spread ~{args.spread:.2%}) …")
        p = dane.synthetic_panel(args.spolki, args.sesje, seed=args.seed, spread_median=args.spread)
        return dane.inject_artifacts(p, seed=args.seed + 1)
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


def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel, events = _panel(args)
    seg = dane.segment_panel(panel, events)
    sections = [_segmentation_report(seg)]
    print(sections[0])
    results: dict = {}

    if args.cmd in ("wohler", "wszystko", "demo"):
        from . import wykresy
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

    if args.cmd in ("pole", "wszystko", "demo"):
        from . import wykresy
        print(f"\nPole płynności: estymator {args.estymator}, {args.surogaty} surogatów fazowych …")
        fld = pole.build_field(panel, seg, estimator=args.estymator)
        ll = pole.lead_lag(fld, n_surrogates=args.surogaty, seed=args.seed)
        fx = pole.estimator_forensics(panel, seg)
        txt = pole.format_report(fld, ll, fx)
        print(txt)
        sections.append(txt)
        wykresy.fig_field(fld, ll, out / "rys3_pole.png")
        results["pole"] = {"forensyka": fx, "istotne_skale": ll.summary()}

    if args.cmd in ("portfel", "wszystko", "demo"):
        R = portfel.complete_returns(panel.masked(seg.ids(panel.shape) >= 0).log_returns())
        if R.shape[1] >= 2:
            div = portfel.diversification(R)
            print("\n" + div.report())
            sections.append(div.report())
            results["portfel"] = div.__dict__

    (out / "raport.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "wyniki.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nGotowe w {time.time() - t0:.0f} s → {out.resolve()}")
    return 0


def run_machine(args) -> int:
    from .maszyna import Konfiguracja, Maszyna

    events = None
    if args.zdarzenia:
        events = dict(dane.DEFAULT_EVENTS)
        events.update(dane.load_events(args.zdarzenia))
    zadania = tuple((float(a), int(b)) for a, b in (z.split(":") for z in args.zadania))
    cfg = Konfiguracja(csv=args.csv, vix_csv=args.vix, out=args.out, seed=args.seed, events=events, L_grid=tuple(args.L),
                       main_L=args.L_main, n_boot=args.boot, gbm_reps=args.gbm, estimator=args.estymator,
                       surrogates=args.surogaty, zadania=zadania, step=args.krok, refit=args.refit,
                       burn_in=args.burn_in)
    wynik = Maszyna(cfg).run()
    print("\n" + wynik.raport())
    print(f"\nWyniki → {Path(cfg.out).resolve()}")
    return 0


def run_morlet(args) -> int:
    from . import morlet, wykresy

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    panel, events = _panel(args)
    seg = dane.segment_panel(panel, events)
    fld = pole.build_field(panel, seg)
    zadania = tuple((float(a), int(b)) for a, b in (z.split(":") for z in args.zadania))
    bts, txt = morlet.run(panel, seg, zadania=zadania, step=args.krok, refit=args.refit, burn_in=args.burn_in,
                          phi=fld.phi)
    print("\n" + txt)
    (out / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    js = {"werdykt": morlet.verdict(bts),
          "wyniki": [{"L": b.L, "H": b.H, "tabela": b.scores().reset_index().to_dict("records")} for b in bts]}
    (out / "wyniki.json").write_text(json.dumps(js, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    wykresy.fig_backtest(bts, min(1, len(bts) - 1), out / "rys5_morlet.png", model=morlet.MAIN)
    print(f"\nWyniki → {out.resolve()}")
    return 0


def run_calki(args) -> int:
    from . import calki, wykresy

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    panel, events = _panel(args)
    seg = dane.segment_panel(panel, events)
    zadania = tuple((float(a), int(b)) for a, b in (z.split(":") for z in args.zadania))
    bts, txt = calki.run(panel, seg, zadania=zadania, step=args.krok, refit=args.refit, burn_in=args.burn_in)
    print("\n" + txt)
    (out / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    integrals = [m for m in bts[0].p if m in calki.NAMES.values()]
    best = max(integrals, key=lambda m: np.mean([b.scores().loc[m, "skill_ll"] for b in bts]))
    js = {"wyniki": [{"L": b.L, "H": b.H, "tabela": b.scores().reset_index().to_dict("records"),
                      "vs_logit_sigma": {m: b.compare(m, "logit σ") for m in integrals}} for b in bts],
          "najlepsza_calka_post_hoc": best}
    (out / "wyniki.json").write_text(json.dumps(js, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    wykresy.fig_backtest(bts, min(1, len(bts) - 1), out / "rys6_calki.png", model=best)
    print(f"\nWyniki → {out.resolve()}  (rys. 6: najlepsza całka post hoc — {best})")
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
    ca = sub.add_parser("calki", help="spread fazowy S_w w pięciu przyczynowych całkach vs benchmark")
    ca.add_argument("--csv", required=True)
    ca.add_argument("--zdarzenia")
    ca.add_argument("--out", default="wyniki_calki")
    ca.add_argument("--zadania", nargs="+", default=["0.10:21", "0.10:63", "0.20:126"])
    ca.add_argument("--krok", type=int, default=5)
    ca.add_argument("--refit", type=int, default=63)
    ca.add_argument("--burn-in", type=int, default=756, dest="burn_in")
    ca.set_defaults(func=run_calki, cmd="calki")
    mo = sub.add_parser("morlet", help="sprawdzenie całki Morleta + przyczynowy predyktor Morleta vs benchmark")
    mo.add_argument("--csv", required=True, help="długi CSV (date, open, high, low, close, Name)")
    mo.add_argument("--zdarzenia", help="CSV ticker,date z dodatkowymi zdarzeniami korporacyjnymi")
    mo.add_argument("--out", default="wyniki_morlet")
    mo.add_argument("--zadania", nargs="+", default=["0.10:21", "0.10:63", "0.20:126"])
    mo.add_argument("--krok", type=int, default=5)
    mo.add_argument("--refit", type=int, default=63)
    mo.add_argument("--burn-in", type=int, default=756, dest="burn_in")
    mo.set_defaults(func=run_morlet, cmd="morlet")
    m = sub.add_parser("maszyna", help="WSZYSTKO naraz: diagnoza + prognoza walk-forward + werdykt vs benchmarki")
    m.add_argument("--csv", help="długi CSV (date, open, high, low, close, Name); brak → panel syntetyczny")
    m.add_argument("--vix", help="CSV date,close z indeksem VIX (np. dane_rynkowe/vix.csv z pobierz_dane.py)")
    m.add_argument("--zdarzenia", help="CSV ticker,date z dodatkowymi zdarzeniami korporacyjnymi")
    m.add_argument("--out", default="wyniki_maszyna")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--L", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30])
    m.add_argument("--L-main", type=float, default=0.20, dest="L_main")
    m.add_argument("--boot", type=int, default=400)
    m.add_argument("--gbm", type=int, default=20)
    m.add_argument("--estymator", choices=pole.ESTIMATORS, default="ar")
    m.add_argument("--surogaty", type=int, default=100)
    m.add_argument("--zadania", nargs="+", default=["0.10:21", "0.10:63", "0.20:126"],
                   help="zadania prognozy L:H, np. 0.10:63 = obsunięcie ≥10%% w 63 sesje")
    m.add_argument("--krok", type=int, default=5, help="co ile sesji dzień prognozy")
    m.add_argument("--refit", type=int, default=63, help="co ile sesji przeuczenie modeli")
    m.add_argument("--burn-in", type=int, default=756, dest="burn_in", help="sesje przed pierwszą prognozą")
    m.set_defaults(func=run_machine)
    for name, help_ in [("demo", "cała analiza na panelu syntetycznym (bez danych)"),
                        ("wohler", "krzywa Wöhlera, skan progu L, benchmark GBM"),
                        ("pole", "pole płynności ψ, falkowy lead-lag, forensyka estymatorów"),
                        ("portfel", "Kartka A: reguła dywersyfikacji, Marczenko–Pastur"),
                        ("wszystko", "wohler + pole + portfel")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--csv", help="długi CSV: date, open, high, low, close, Name/ticker")
        p.add_argument("--zdarzenia", help="CSV ticker,date z dodatkowymi zdarzeniami korporacyjnymi")
        p.add_argument("--out", default="wyniki", help="katalog wyników (domyślnie ./wyniki)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--L", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30], help="progi obsunięcia")
        p.add_argument("--L-main", type=float, default=0.20, dest="L_main")
        p.add_argument("--boot", type=int, default=400, help="repliki bootstrapu po spółkach")
        p.add_argument("--gbm", type=int, default=20, help="repliki benchmarku GBM")
        p.add_argument("--estymator", choices=pole.ESTIMATORS, default="ar", help="rdzeń modułu pola ψ")
        p.add_argument("--surogaty", type=int, default=100)
        if name == "demo":
            p.add_argument("--spolki", type=int, default=80)
            p.add_argument("--sesje", type=int, default=1259)
            p.add_argument("--spread", type=float, default=0.002, help="mediana spreadu (0.002 = 20 pb)")
    args = ap.parse_args(argv)
    return args.func(args) if hasattr(args, "func") else run(args)
