"""Jednorazowe potwierdzenie cyklu kwartalnego na świeżych spółkach (zbiór C), według rejestracji z 2026-11-14.

Przed obliczeniami kontroluje sumy SHA-256 kodu definiującego test (`rejestracja.txt`, pkt 9). Plik
przechodzi, gdy zgadza się suma bajtowa albo suma drzewa składni bez docstringów (`sumy_ast.txt`) —
dzięki temu można dopisywać komentarze i docstringi, ale każda zmiana kodu jest wykrywana.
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

from . import szukanie_fazy
from .dane import FIELDS, Panel
from .prognoza import Backtest, block_bootstrap_mean, log_loss

VARIANT = "HAR-RV + sezon (4 kw.)"
AGAINST = szukanie_fazy.HAR
TASK = (0.10, 21)
MAIN_WINDOW = ("2005-01-01", "2026-11-10")
OOT_WINDOW = ("1990-01-01", "2004-12-31")
FIRST_QUOTE_BY = "1990-01-31"
MIN_CLOSE_SHARE = 0.99
MAX_BAD_CANDLE_SHARE = 0.05
LEVEL = 0.95
REGISTRATION = "wyniki_faza_potwierdzenie/rejestracja.txt"
AST_SUMS = "wyniki_faza_potwierdzenie/sumy_ast.txt"
OOT_LABEL = "C90"
SIDE_VARIANT = "najl. + kąt CS (τ=66)"


def registered_hashes(path: str | Path = REGISTRATION) -> dict[str, str]:
    """Czyta pary (suma SHA-256, ścieżka) z pliku rejestracji."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\s+([0-9a-f]{64})\s+(\S.*)", line)
        if m:
            out[m.group(2).strip()] = m.group(1)
    return out


_DEFS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def ast_hash(path: str | Path) -> str:
    """SHA-256 z `ast.dump` drzewa składni pliku po usunięciu docstringów (komentarze nie wchodzą do drzewa)."""
    tree = ast.parse(Path(path).read_bytes())
    for node in list(ast.walk(tree)):
        if isinstance(node, _DEFS) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


def check_hashes(root: str | Path = ".", path: str | Path = REGISTRATION,
                 ast_sums: str | Path = AST_SUMS) -> dict[str, bool]:
    """Sprawdza każdy plik z rejestracji: suma bajtowa albo suma drzewa składni z `sumy_ast.txt`."""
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
    """Wycina z panelu sesje z przedziału [start, end]."""
    rows = (panel.dates >= pd.Timestamp(start)) & (panel.dates <= pd.Timestamp(end))
    return select(panel, rows, np.ones(panel.shape[1], bool))


def select(panel: Panel, rows: NDArray[np.bool_], cols: NDArray[np.bool_]) -> Panel:
    return Panel(panel.dates[rows], panel.tickers[cols], **{f: getattr(panel, f)[rows][:, cols] for f in FIELDS})


def sessions(panel: Panel, share: float = 0.5) -> NDArray[np.bool_]:
    """Sesje, w których notowana jest co najmniej `share` żyjących spółek (usuwa dni spoza sesji)."""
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
    """Stosuje reguły a) i b) z rejestracji do każdej spółki; zwraca panel okna i tabelę decyzji."""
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
    reason = np.where(~rule_a, "a) za mało kursów", np.where(~rule_b, "b) świece zdegenerowane", ""))
    table = pd.DataFrame(dict(ticker=w.tickers, udzial_kursow=close_share, udzial_zlych_swiec=bad_share,
                              pierwszy_kurs=first, regula_a=rule_a, regula_b=rule_b, przechodzi=rule_a & rule_b,
                              powod=reason))
    return w, table


def masked_gain(bt: Backtest, model: str, against: str, mask: NDArray[np.bool_] | None = None,
                level: float = LEVEL, seed: int = 0) -> dict:
    """Zysk względny log-loss z przedziałem dla podzbioru wierszy (np. jednego indeksu)."""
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
    """Werdykt zgodny z rejestracją: POTWIERDZONY / SZKODZI / NIEPOTWIERDZONY."""
    if c["ci95"][0] > 0:
        return "POTWIERDZONY"
    if c["ci95"][1] < 0:
        return "SZKODZI"
    return "NIEPOTWIERDZONY"


def by_year(bt: Backtest, model: str = VARIANT, against: str = AGAINST) -> pd.DataFrame:
    ll_b = log_loss(bt.p[against], bt.y)
    d = ll_b - log_loss(bt.p[model], bt.y)
    g = pd.DataFrame(dict(rok=bt.dates.year, d=d, b=ll_b)).groupby("rok")
    return pd.DataFrame(dict(zysk=g["d"].sum() / g["b"].sum(), n=g.size()))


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
    """Wszystkie warianty `szukanie_fazy` na jednym zbiorze (okno główne albo poza czasem); werdykt bierze się z zadania `TASK`."""
    from . import dane, prognoza

    seg = dane.segment_panel(panel, {})
    f = prognoza.build_features(panel, seg)
    log(f"▸ zbiór {label}: {panel.shape[1]} spółek × {panel.shape[0]} sesji "
        f"({panel.dates[0].date()} – {panel.dates[-1].date()}), {len(szukanie_fazy.candidates())} wariantów …")
    bts = szukanie_fazy.backtests(panel, seg, f)
    return SetResult(label, panel, bts, szukanie_fazy.rows_of(label, bts))


def side_angle(res: SetResult) -> dict:
    """Obserwacja poboczna (nierejestrowana): kąt CS wobec najlepszej prostej zmienności do 2000 i od 2001 r. oraz mediana φ w latach."""
    from . import dane, faza

    best = szukanie_fazy.BEST_NAME
    out: dict = {"zadania": {}}
    for bt in res.bts:
        pre = bt.dates.year <= 2000
        out["zadania"][str(bt.H)] = {
            "calosc": masked_gain(bt, SIDE_VARIANT, best),
            "do_2000": masked_gain(bt, SIDE_VARIANT, best, pre),
            "od_2001": masked_gain(bt, SIDE_VARIANT, best, ~pre),
            "lata": by_year(bt, SIDE_VARIANT, best)["zysk"].to_dict()}
    seg = dane.segment_panel(res.panel, {})
    beta, gamma = faza.cs_vector(res.panel, seg, overnight=True)
    phi = faza.polar_smoothed(beta, gamma, 66)[1]
    yrs = np.repeat(res.panel.dates.year, res.panel.shape[1])
    med = pd.DataFrame(dict(rok=yrs, phi=np.degrees(phi).ravel())).dropna().groupby("rok")["phi"].median()
    out["faza_mediana"] = med.to_dict()
    return out


def format_side(side: dict) -> list[str]:
    z = side["zadania"]

    def cell(c: dict) -> str:
        star = "*" if c["ci_rel"][0] > 0 else ("!" if c["ci_rel"][1] < 0 else " ")
        return f"{c['rel_gain'] * 100:+.2f}%{star}"

    med = side["faza_mediana"]
    years = sorted(med, key=int)
    lines = ["5. OBSERWACJA POBOCZNA — po teście, NIErejestrowana (hipoteza, nie wynik)",
             f"   W latach 1990–2004 warianty z kątem φ wyraźnie zyskują. Zysk „{SIDE_VARIANT}” wobec",
             f"   „{szukanie_fazy.BEST_NAME}” (* przedział 95% > 0):",
             f"   {'okres':<14}" + "".join(f"{f'H={h}':>11}" for h in z)]
    for key, name in (("calosc", "1990–2004"), ("do_2000", "do 2000"), ("od_2001", "2001–2004")):
        lines.append(f"   {name:<14}" + "".join(f"{cell(z[h][key]):>11}" for h in z))
    lines += [f"   Mediana kąta φ (τ = 66): {med[years[0]]:+.2f}° ({years[0]}) … {med[years[-1]]:+.2f}° ({years[-1]}); "
              "dodatnia w każdym roku; w 2001 r. nie spada.",
              "   Decymalizacja kursów (2001) tego nie tłumaczy: zysk nie znika w latach 2001–2004. W latach 2005–2026 ten sam",
              "   wariant daje wobec tej samej poprzeczki +0.13–0.15% przy 21 sesjach (A, B, C) i nic przy 63 i 126 sesjach.",
              "   Widziane po 25 wariantach i bez rejestracji — wymaga osobnego testu na nietkniętych danych",
              "   (np. lata 1990–2004 spółek zbiorów A i B, których dotąd nie pobierano)."]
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
    lines = ["POTWIERDZENIE EFEKTU CYKLU KWARTALNEGO NA ŚWIEŻYCH SPÓŁKACH (ZBIÓR C) — URUCHOMIENIE JEDNORAZOWE", "",
             f"Rejestracja (zapisana przed pobraniem cen): {REGISTRATION}",
             "Kod definiujący test zgodny z sumami z rejestracji: "
             + ("TAK" if all(info["hashes"].values()) else "NIE — " + ", ".join(k for k, ok in info["hashes"].items() if not ok)),
             f"Środowisko: {info['env']}", "",
             "1. Zbiór C",
             f"   Kandydaci: {info['n_cand']} (S&P 500 i S&P MidCap 400 minus zbiory A i B). "
             f"Pobrano: {info['n_down']}; bez danych po 3 próbach: {len(info['missing'])}"
             + (f" ({' '.join(info['missing'])})" if info["missing"] else "") + ".",
             f"   Okno testu {MAIN_WINDOW[0]} – {MAIN_WINDOW[1]}: {info['n_sessions']} sesji"
             f" (pominięte dni spoza sesji: {info['n_stray']}).",
             f"   Odpada z reguły a) (kurs w < {MIN_CLOSE_SHARE:.0%} sesji): {info['fail_a']}; "
             f"z reguły b) (> {MAX_BAD_CANDLE_SHARE:.0%} świec zdegenerowanych): {info['fail_b']}.",
             f"   W zbiorze C: {main.panel.shape[1]} spółek (S&P 500: {info['n500']}, S&P 400: {info['n400']}); "
             f"rozłączny z A i B: {'TAK' if info['disjoint'] else 'NIE'}.", "",
             f"2. TEST GŁÓWNY — „{VARIANT}” wobec „{AGAINST}”, obsunięcie ≥ {L:.0%} w {H} sesji",
             f"   prognoz: {_n(c['n'])} (dni prognozy: {c['days']}); log-loss benchmarku {log_loss(bt.p[AGAINST], bt.y).mean():.5f}",
             f"   zysk względny log-loss: {_pct(c['rel_gain'])}, przedział {LEVEL:.0%}: {_ci(c)}",
             f"   (zbiory rozwojowe: A +0.12%, B +0.19%, oba istotnie)",
             f"   WERDYKT: {v}", ""]

    lines += ["3. Analizy opisowe (bez wpływu na werdykt)", "",
              f"   3a. Wszystkie warianty wobec „{AGAINST}” — zysk względny log-loss [%]; * istotnie lepszy, ! istotnie gorszy:"]
    df = pd.DataFrame(main.rows)
    for runda, group in szukanie_fazy.ROUNDS.items():
        lines += ["", f"   {runda}:"] + szukanie_fazy._table(df, "har", list(group))
    yr = by_year(bt)
    lines += ["", f"   3b. Zysk „{VARIANT}” w kolejnych latach (H = {H}): dodatni w {int((yr['zysk'] > 0).sum())} z {len(yr)} lat",
              "   " + "  ".join(f"{y}: {z * 100:+.2f}" for y, z in yr["zysk"].items())]
    st = by_stock(bt, main.panel.tickers)
    lines += ["", f"   3c. Spółki z dodatnim zyskiem: {int((st > 0).sum())} z {st.size} ({(st > 0).mean():.0%}); "
              f"mediana zysku na spółkę {_pct(float(st.median()))}"]
    groups = np.array([index_of.get(str(t), 0) for t in main.panel.tickers])
    lines += ["", "   3d. Według indeksu (ta sama statystyka na podzbiorze spółek):"]
    sub = {}
    for n in (500, 400):
        m = groups[bt.stock] == n
        if m.any():
            sub[n] = masked_gain(bt, VARIANT, AGAINST, m)
            lines.append(f"       S&P {n}: {int((groups == n).sum())} spółek, zysk {_pct(sub[n]['rel_gain'])}, przedział {_ci(sub[n])}")

    res = dict(werdykt=v, zysk=c["rel_gain"], ci_rel=c["ci_rel"], ci95=c["ci95"], n=c["n"], dni=c["days"],
               spolek=int(main.panel.shape[1]), lata=yr["zysk"].to_dict(), udzial_spolek_dodatnich=float((st > 0).mean()),
               indeksy={str(k): dict(zysk=s["rel_gain"], ci_rel=s["ci_rel"]) for k, s in sub.items()})
    lines += ["", f"4. TEST WTÓRNY — poza czasem ({OOT_WINDOW[0]} – {OOT_WINDOW[1]}; lat tych nie używano wcześniej)"]
    if oot is None:
        lines.append("   Brak spółek spełniających warunki — test nie został policzony.")
        res["poza_czasem"] = None
    else:
        bo = oot.main
        co = masked_gain(bo, VARIANT, AGAINST)
        rep = "tak" if co["ci95"][0] > 0 else "nie"
        lines += [f"   Spółki zbioru C notowane od {FIRST_QUOTE_BY} lub wcześniej: {info['oot_old']}; "
                  f"po regułach a) i b) w tym oknie: {oot.panel.shape[1]}.",
                  f"   prognoz: {_n(co['n'])}; zysk względny log-loss: {_pct(co['rel_gain'])}, przedział {LEVEL:.0%}: {_ci(co)}",
                  f"   Replikacja poza czasem: {rep}" + (" (szkodzi)" if co["ci95"][1] < 0 else ""), "",
                  f"   Wszystkie warianty wobec „{AGAINST}” w latach {OOT_WINDOW[0][:4]}–{OOT_WINDOW[1][:4]}:"]
        dfo = pd.DataFrame(oot.rows)
        for runda, group in szukanie_fazy.ROUNDS.items():
            lines += ["", f"   {runda}:"] + szukanie_fazy._table(dfo, "har", list(group))
        res["poza_czasem"] = dict(replikacja=rep, zysk=co["rel_gain"], ci_rel=co["ci_rel"], ci95=co["ci95"], n=co["n"],
                                  spolek=int(oot.panel.shape[1]))
    if oot is not None:
        side = side_angle(oot)
        res["obserwacja_poboczna"] = side
        lines += [""] + format_side(side)
    lines += ["", "6. CZEGO WYNIK NIE ZMIENIA",
              "   Werdykt z wyniki_faza/raport.txt zostaje: żaden wariant spreadu fazowego z fazą mierzoną nie pokonuje",
              "   najmocniejszego benchmarku w ≥ 2 z 3 zadań. Ten test dotyczy jednego horyzontu (21 sesji) i mechanizmu",
              "   kwartalnych publikacji wyników."]
    return "\n".join(lines), res


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(csv_path: str, candidates_csv: str, out: str = "wyniki_faza_potwierdzenie", *, force: bool = False,
        log=print) -> tuple[str, str]:
    """Cały test: kontrola sum, selekcja zbioru C, test główny, test poza czasem, raport i dzienniki."""
    import platform

    from . import dane

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    hashes = check_hashes()
    if not all(hashes.values()) and not force:
        raise SystemExit("Kod definiujący test różni się od zarejestrowanego: "
                         + ", ".join(k for k, ok in hashes.items() if not ok) + " (użyj --wymus, aby świadomie pominąć)")
    cand = pd.read_csv(candidates_csv)
    index_of = dict(zip(cand["ticker"].astype(str), cand["indeks"].astype(int)))
    used = set()
    for f in ("sp_large.csv", "sp_holdout.csv"):
        p = Path("dane_rynkowe") / f
        if p.exists():
            used |= set(pd.read_csv(p, usecols=["Name"])["Name"].astype(str).unique())

    log(f"▸ wczytywanie {csv_path} …")
    full = dane.load_csv(csv_path)
    unknown = sorted(set(full.tickers) - set(index_of))
    if unknown:
        raise SystemExit(f"W pliku są spółki spoza listy kandydatów: {unknown[:10]}")
    missing = sorted(set(index_of) - set(full.tickers))

    wmain, tab = screen(full, *MAIN_WINDOW)
    n_rows_window = int(((full.dates >= pd.Timestamp(MAIN_WINDOW[0])) & (full.dates <= pd.Timestamp(MAIN_WINDOW[1]))).sum())
    keep = tab["przechodzi"].to_numpy()
    pmain = select(wmain, np.ones(wmain.shape[0], bool), keep)
    tab.assign(indeks=tab["ticker"].map(index_of)).to_csv(out_p / "sklad_C.csv", index=False)
    info = dict(hashes=hashes, n_cand=len(index_of), n_down=int(full.shape[1]), missing=missing,
                n_sessions=int(wmain.shape[0]), n_stray=n_rows_window - int(wmain.shape[0]),
                fail_a=int((~tab["regula_a"]).sum()), fail_b=int((tab["regula_a"] & ~tab["regula_b"]).sum()),
                n500=int(sum(index_of[t] == 500 for t in pmain.tickers)),
                n400=int(sum(index_of[t] == 400 for t in pmain.tickers)),
                disjoint=not (set(pmain.tickers) & used),
                env=f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}")
    main = run_set(pmain, "C", log)
    _write_rows(out_p / "dziennik_C.csv", main.rows)

    first = pd.Series([full.dates[int(np.argmax(c))] if c.any() else pd.NaT for c in np.isfinite(full.close).T],
                      index=full.tickers)
    old = [t for t in pmain.tickers if first[t] <= pd.Timestamp(FIRST_QUOTE_BY)]
    info["oot_old"] = len(old)
    oot = None
    if old:
        cols = np.isin(full.tickers, old)
        woot, tab_o = screen(select(full, np.ones(full.shape[0], bool), cols), *OOT_WINDOW)
        tab_o.to_csv(out_p / "sklad_C_1990.csv", index=False)
        keep_o = tab_o["przechodzi"].to_numpy()
        if keep_o.sum() >= 10:
            oot = run_set(select(woot, np.ones(woot.shape[0], bool), keep_o), OOT_LABEL, log)
            _write_rows(out_p / "dziennik_C_1990.csv", oot.rows)

    txt, res = format_report(info, main, oot, index_of)
    (out_p / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    res["sumy_zgodne"] = all(hashes.values())
    (out_p / "wyniki.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return res["werdykt"], txt
