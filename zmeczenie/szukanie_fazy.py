"""Szukanie z protokołem: czy spread fazowy z fazą *mierzoną* pokonuje benchmarki zmienności?

Warianty (rundy F1–F3) są zdefiniowane w `ROUNDS` i oceniane na dwóch rozłącznych zbiorach rozwojowych.
Reguła z `wyniki_faza/protokol.txt`: wariant przechodzi do potwierdzenia, jeśli wobec „HAR-RV z zakresem”
jest istotnie lepszy w obu zbiorach w co najmniej 2 zadaniach i nigdzie istotnie gorszy.

Uwaga: plik jest objęty kontrolą sum z rejestracji (`wyniki_faza_potwierdzenie/`) — zmiana kodu (nie
docstringów) unieważnia tę kontrolę.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import faza, odpornosc
from .dane import Panel, Segmentation
from .prognoza import Backtest, Features
from .szukanie import TASKS, WINNER, Bank, build_bank, evaluate, pairs_full

Array = NDArray[np.float64]

HAR = "HAR-RV z zakresem"
BEST_NAME = "najlepsza prosta zmienność"
HAR_TR = "HAR-TR (kontrola)"
SIGMA = "logit σ"
BEST = odpornosc.BEST
HAR_COLS = odpornosc.SPECS[HAR][1]
MODULI = ("ln_sigma60", "ln_A_h1", "ln_A_h5", "ln_A_h22")
CYCLE = ("cykl_re", "cykl_im")

ROUNDS: dict[str, dict[str, tuple[str, ...]]] = {
    "F1 — fazy dodane do „najlepszej prostej zmienności”": {
        "najl. + kąt CS (τ=22)": BEST + ("faza_cs_22",),
        "najl. + kąt CS (τ=66)": BEST + ("faza_cs_66",),
        "najl. + kąt skal n=5, 22": BEST + ("faza_n5_22", "faza_n22_22"),
        "najl. + półobroty": BEST + ("polobroty_22",),
        "najl. + cykl Morleta": BEST + CYCLE,
        "najl. + sezon (8 kw.)": BEST + ("sezon_naprzod_q8", "sezon_wstecz_q8"),
        "najl. + sezon (4 kw.)": BEST + ("sezon_naprzod_q4", "sezon_wstecz_q4"),
        "najl. + cykl Morleta + sezon (8 kw.)": BEST + CYCLE + ("sezon_naprzod_q8", "sezon_wstecz_q8"),
        "σ + moduł + kąt CS": ("ln_sigma60", "ln_A_22", "faza_cs_22"),
        "σ + moduł + cykl Morleta": ("ln_sigma60", "ln_A_22") + CYCLE,
        "σ + moduł + sezon (8 kw.)": ("ln_sigma60", "ln_A_22", "sezon_naprzod_q8", "sezon_wstecz_q8"),
    },
    "F2 — HAR na module |Z| i fazy dodane do HAR-RV": {
        "HAR(|Z|)": MODULI,
        "HAR(|Z|) + kąt (τ=66)": MODULI + ("faza_raw_66",),
        "HAR(|Z|) + kąt z korektą (τ=66)": MODULI + ("faza_cs_66",),
        "HAR(|Z|) + cykl": MODULI + CYCLE,
        "HAR(|Z|) + kąt + cykl": MODULI + ("faza_raw_66",) + CYCLE,
        "HAR-RV + kąt (τ=66)": HAR_COLS + ("faza_raw_66",),
        "HAR-RV + cykl": HAR_COLS + CYCLE,
        "HAR-RV + kąt + cykl": HAR_COLS + ("faza_raw_66",) + CYCLE,
        HAR_TR: ("ln_sigma60", "ln_tr_1", "ln_tr_5", "ln_tr_22"),
    },
    "F3 — faza kierunkowa i indeks sezonowy na HAR-RV": {
        "HAR-RV + asymetria zakresu (τ=22)": HAR_COLS + ("faza_asym_22",),
        "HAR-RV + asymetria zakresu (τ=66)": HAR_COLS + ("faza_asym_66",),
        "HAR-RV + asymetria zwrotów (τ=22)": HAR_COLS + ("faza_semi_22",),
        "HAR-RV + sezon (4 kw.)": HAR_COLS + ("sezon_naprzod_q4", "sezon_wstecz_q4"),
        "HAR-RV + asymetria zakresu (τ=22) + cykl": HAR_COLS + ("faza_asym_22",) + CYCLE,
    },
}
AGAINST = (("har", HAR), ("best", BEST_NAME), ("sigma", SIGMA))


def true_range_columns(panel: Panel, segmentation: Segmentation) -> dict[str, Array]:
    """Kontrolny benchmark HAR na true range (zakres z poprzednim zamknięciem) w skalach 1, 5, 22."""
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
    """Spłaszcza rundy do słownika {nazwa wariantu: kolumny}."""
    return {name: cols for group in (ROUNDS if rounds is None else rounds).values() for name, cols in group.items()}


def backtests(panel: Panel, segmentation: Segmentation, f: Features, tasks=TASKS,
              rounds: dict[str, dict[str, tuple[str, ...]]] | None = None, **kw) -> list[Backtest]:
    """Backtesty wszystkich wariantów, benchmarków i kontroli HAR-TR dla listy zadań."""
    bank = build_bank(panel, segmentation, f)
    extra = faza.phase_columns(panel, segmentation, r=f.r)
    extra.update(true_range_columns(panel, segmentation))
    specs = {k: odpornosc.SPECS[k] for k in (WINNER, HAR, BEST_NAME)}
    specs.update({k: ("logit", v) for k, v in candidates(rounds).items()})
    out = []
    for L, H in tasks:
        cols = dict(bank.cols)
        cols.update(odpornosc.vol_columns(panel, segmentation, f, H))
        cols.update(extra)
        out.append(evaluate(f, Bank(cols=cols, S=bank.S), L, H, specs, **kw))
    return out


def rows_of(label: str, bts: list[Backtest], rounds: dict[str, dict[str, tuple[str, ...]]] | None = None) -> list[dict]:
    """Wiersze dziennika: zysk względny i przedział 95% każdego wariantu wobec trzech benchmarków."""
    rows = []
    for runda, group in (ROUNDS if rounds is None else rounds).items():
        for name, cols in group.items():
            for bt in bts:
                r = dict(runda=runda.split(" ")[0], zbior=label, wariant=name, L=bt.L, H=bt.H, n=int(bt.y.size), cech=len(cols))
                for tag, against in AGAINST:
                    c = bt.compare(name, against)
                    r[f"zysk_{tag}"] = round(c["rel_gain"], 6)
                    r[f"lo_{tag}"] = round(c["ci95"][0], 7)
                    r[f"hi_{tag}"] = round(c["ci95"][1], 7)
                rows.append(r)
    return rows


def qualifies(df: pd.DataFrame, tag: str = "har") -> pd.DataFrame:
    """Stosuje regułę z protokołu wobec benchmarku `tag`; kolumna `przechodzi` to werdykt."""
    g = df.assign(win=df[f"lo_{tag}"] > 0, loss=df[f"hi_{tag}"] < 0)
    per_set = g.groupby(["wariant", "zbior"]).agg(wins=("win", "sum"), losses=("loss", "sum"), mean=(f"zysk_{tag}", "mean"))
    out = per_set.groupby("wariant").agg(min_wins=("wins", "min"), losses=("losses", "sum"), mean=("mean", "mean"))
    out["przechodzi"] = (out["min_wins"] >= 2) & (out["losses"] == 0)
    return out.sort_values("mean", ascending=False)


def _acf(x: Array, lag: int) -> float:
    """Autokorelacja z opóźnieniem `lag` dla całej macierzy (pary skończone, wspólna średnia)."""
    a, b = x[lag:], x[:-lag]
    m = np.isfinite(a) & np.isfinite(b)
    ca, cb = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((ca * cb).mean() / np.sqrt((ca**2).mean() * (cb**2).mean()))


def diagnostics(panel: Panel, segmentation: Segmentation) -> dict:
    """Diagnostyki: błąd tożsamości biegunowej, kwantyle kąta φ, siła cyklu kwartalnego różnych nośników."""
    beta, gamma = faza.cs_vector(panel, segmentation, overnight=True)
    beta_r, gamma_r = faza.cs_vector(panel, segmentation, overnight=False)
    A, phi = faza.polar(beta, gamma)
    alpha = (np.sqrt(beta) - np.sqrt(gamma)) / (np.sqrt(2.0) - 1.0)
    with np.errstate(invalid="ignore"):
        err = float(np.nanmax(np.abs(faza.alpha_from_polar(A, phi) - alpha)))
        sw = np.abs(2.0 * np.tanh(alpha * np.exp(1j * np.pi / 4) / 2.0))
    phi66 = faza.polar_smoothed(beta, gamma, 66)[1]
    carriers = {"moduł |Z| bez korekty luki": np.sqrt(beta_r + gamma_r), "moduł |Z| z korektą overnight": A,
                "|S_w| (stała faza, Kartka B)": sw}
    season = {}
    for name, a in carriers.items():
        x = faza.relative_amplitude(a)
        peak = max(_acf(x, L) for L in (62, 63, 64))
        bg = float(np.median([_acf(x, L) for L in list(range(45, 56)) + list(range(72, 83))]))
        season[name] = (peak, bg)
    x = faza.relative_amplitude(np.sqrt(beta_r + gamma_r))
    idx = np.log(faza.seasonal_index(x, panel.dates, 21, forward=True, quarters=4))
    fut = pd.DataFrame(x).rolling(21, min_periods=15).mean().shift(-21).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = np.log(fut)
    m = np.isfinite(idx) & np.isfinite(lf)
    return dict(blad_tozsamosci=err, kat_kwantyle=np.degrees(np.nanquantile(phi66, [0.05, 0.5, 0.95])),
                sezonowosc=season, korelacja_indeksu=float(np.corrcoef(idx[m], lf[m])[0, 1]))


def _table(df: pd.DataFrame, tag: str, names: list[str]) -> list[str]:
    sets = list(dict.fromkeys(df["zbior"]))
    hs = sorted(df["H"].unique())
    head = f"   {'wariant':<42}" + "".join(f"{f'{z} H={h}':>10}" for z in sets for h in hs) + f"{'średnio':>10}"
    lines = [head]
    for name in names:
        d = df[df["wariant"] == name]
        cells = []
        for z in sets:
            for h in hs:
                r = d[(d["zbior"] == z) & (d["H"] == h)].iloc[0]
                mark = "*" if r[f"lo_{tag}"] > 0 else ("!" if r[f"hi_{tag}"] < 0 else " ")
                cells.append(f"{r[f'zysk_{tag}'] * 100:+.2f}{mark}")
        lines.append(f"   {name:<42}" + "".join(f"{c:>10}" for c in cells) + f"{d[f'zysk_{tag}'].mean() * 100:>+10.2f}")
    return lines


def format_report(rows: list[dict], diag: dict[str, dict], sizes: dict[str, int]) -> tuple[str, pd.DataFrame]:
    """Raport tekstowy szukania i tabela kwalifikacji."""
    df = pd.DataFrame(rows)
    q = qualifies(df)
    n_var = df["wariant"].nunique() - 1
    lines = ["SPREAD FAZOWY Z FAZĄ MIERZONĄ — CZY POKONUJE BENCHMARKI?", "",
             "Protokół i reguły (zapisane przed oceną): wyniki_faza/protokol.txt; dziennik prób: dziennik.csv.",
             "Zbiory rozwojowe: " + ", ".join(f"{k} = {v} spółek" for k, v in sizes.items()) + ".", "",
             "1. Przebudowa wzoru",
             "   Stare: S_w = 2·tanh(α·e^{iπ/4}/2) — stała faza, odwracalna funkcja jednego szeregu α.",
             "   Nowe:  Z = e^{−iπ/4}(√β + i√γ) = A·e^{iφ};  α = −(2 + √2)·A·sin φ  (spread = moduł × sinus fazy).",
             "   Kąt π/4 to kierunek dyfuzji (E β = E γ); faza φ mierzy odejście od niej."]
    for label, d in diag.items():
        k = d["kat_kwantyle"]
        lines.append(f"   Zbiór {label}: błąd tożsamości {d['blad_tozsamosci']:.1e}; kąt φ (τ = 66) 5/50/95%: "
                     f"{k[0]:+.2f}° / {k[1]:+.2f}° / {k[2]:+.2f}°")
    lines += ["", "2. Nośnik cyklu kwartalnego — autokorelacja amplitudy względnej przy 63 sesjach (i tło):"]
    for label, d in diag.items():
        for name, (peak, bg) in d["sezonowosc"].items():
            lines.append(f"   {label}: {name:<32} {peak:+.3f}  (tło {bg:+.3f}, nadwyżka {peak - bg:+.3f})")
    lines.append("   Indeks sezonowy a względny zakres w kolejnych 21 sesjach — korelacja: "
                 + ", ".join(f"{label} {d['korelacja_indeksu']:+.2f}" for label, d in diag.items()))
    lines += ["", f"3. Szukanie — liczba wariantów: {n_var} (+ benchmark kontrolny HAR-TR). Zysk względny log-loss [%];",
              "   * istotnie lepszy, ! istotnie gorszy (CI 95%, bootstrap blokowy po datach)."]
    for tag, nazwa in AGAINST[:2]:
        for runda, group in ROUNDS.items():
            lines += ["", f"   {runda} — wobec „{nazwa}”:"] + _table(df, tag, list(group))
    lines += ["", "4. Reguła z protokołu wobec najmocniejszego benchmarku („HAR-RV z zakresem”):",
              "   do potwierdzenia przechodzi wariant istotnie lepszy w OBU zbiorach w ≥ 2 z 3 zadań, nigdzie istotnie gorszy.",
              f"   {'wariant':<42}{'min. wygranych':>15}{'przegranych':>13}{'średni zysk':>13}  przechodzi"]
    for name, r in q.iterrows():
        if name == HAR_TR:
            continue
        lines.append(f"   {name:<42}{int(r.min_wins):>15}{int(r.losses):>13}{r['mean'] * 100:>+12.2f}%  {'TAK' if r.przechodzi else 'nie'}")
    passed = [n for n, r in q.iterrows() if r.przechodzi and n != HAR_TR]
    lines += ["", "5. WERDYKT"]
    if passed:
        lines.append("   Do potwierdzenia na świeżych spółkach przechodzi: " + ", ".join(passed) + ".")
    else:
        lines += ["   ŻADEN wariant nie spełnia reguły. Spread fazowy z fazą mierzoną NIE pokonuje najmocniejszego benchmarku.",
                  "   Potwierdzenie na świeżych spółkach nie zostało uruchomione — nie ma czego potwierdzać."]
    return "\n".join(lines), q


def run(csv_a: str, csv_b: str, out: str = "wyniki_faza", log=print) -> tuple[bool, str]:
    """Uruchamia szukanie na zbiorach A i B, zapisuje raport i powtórzony dziennik; zwraca (czy coś przeszło, raport)."""
    from . import dane, prognoza

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    rows, diag, sizes = [], {}, {}
    for label, path, events in (("A", csv_a, None), ("B", csv_b, {})):
        p = dane.load_csv(path)
        seg = dane.segment_panel(p) if events is None else dane.segment_panel(p, events)
        f = prognoza.build_features(p, seg)
        log(f"▸ zbiór {label}: {p.shape[1]} spółek — {len(candidates())} wariantów × {len(TASKS)} zadania …")
        rows += rows_of(label, backtests(p, seg, f))
        diag[label] = diagnostics(p, seg)
        sizes[label] = p.shape[1]
    txt, q = format_report(rows, diag, sizes)
    (out_p / "raport.txt").write_text(txt + "\n", encoding="utf-8")
    with (out_p / "dziennik_powtorka.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return bool(q.drop(index=HAR_TR, errors="ignore")["przechodzi"].any()), txt
