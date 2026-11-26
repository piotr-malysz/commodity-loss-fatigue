"""Orkiestrator: `Maszyna(Konfiguracja(...)).run()` łączy wszystkie moduły notatki w jeden przebieg.

Dane → segmentacja → diagnoza (krzywa Wöhlera, pole płynności, dywersyfikacja) → prognoza walk-forward →
werdykt wobec benchmarków → zapis raportu, JSON-a i rysunków.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import dane, pole, portfel, prognoza, wohler
from .teoria import TRADING_DAYS


@dataclass
class Konfiguracja:
    """Parametry przebiegu: dane, progi L, zadania (L, H), parametry backtestu i bootstrapu."""
    csv: str | None = None
    vix_csv: str | None = None
    out: str = "wyniki_maszyna"
    seed: int = 0
    events: dict | None = None
    L_grid: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
    main_L: float = 0.20
    n_boot: int = 400
    gbm_reps: int = 20
    estimator: str = "ar"
    surrogates: int = 100
    zadania: tuple[tuple[float, int], ...] = ((0.10, 21), (0.10, 63), (0.20, 126))
    glowne_zadanie: int = 1
    step: int = 5
    refit: int = 63
    burn_in: int = 756
    wrazliwosc_od: int | None = 2012
    synth_tickers: int = 100
    synth_days: int = 2520
    figures: bool = True


@dataclass
class WynikMaszyny:
    """Wszystkie wyniki jednego przebiegu wraz z czasami etapów."""
    cfg: Konfiguracja
    opis_danych: str
    segmentacja: dane.Segmentation
    wohler: wohler.WohlerResult
    ex_ante: dict[str, tuple[float, tuple[float, float]]]
    pole: pole.LiquidityField
    lead_lag: pole.LeadLag
    forensyka: dict
    dywersyfikacja: portfel.Diversification | None
    backtesty: list[prognoza.Backtest] = field(default_factory=list)
    czasy: dict[str, float] = field(default_factory=dict)


    def werdykt(self) -> list[dict]:
        out = []
        for bt in self.backtesty:
            for b in prognoza.BENCHMARKS:
                c = bt.compare("MASZYNA", b, seed=self.cfg.seed)
                out.append(dict(L=bt.L, H=bt.H, **c, werdykt=prognoza.verdict_of(c)))
        return out

    def raport(self) -> str:
        seg = self.segmentacja
        lines = ["=" * 78, "MASZYNA ANALITYCZNA — zmęczenie materiału rynkowego i pole płynności", "=" * 78,
                 self.opis_danych,
                 f"Segmentacja: {len(seg.segments)} segmentów, błędne odczyty: {len(seg.bad_prints)}, "
                 f"cięcia zdarzeń: {len(seg.event_cuts)}, skoki do weryfikacji: {len(seg.candidates)}", ""]
        lines += ["I. DIAGNOZA", "", wohler.format_report(self.wohler), ""]
        lines.append("  Ex ante (σ znane w dniu startu epizodu; notatka: 0,57 dla σ z 60 sesji):")
        for k, (m, (lo, hi)) in self.ex_ante.items():
            lines.append(f"    {k:<34} m̂ = {m:.3f}  CI95 [{lo:.3f}; {hi:.3f}]")
        lines += ["", pole.format_report(self.pole, self.lead_lag, self.forensyka), ""]
        if self.dywersyfikacja is not None:
            lines += [self.dywersyfikacja.report(), ""]
        lines += ["II. PROGNOZA — walk-forward, P(obsunięcie ≥ L w ciągu H sesji)", ""]
        for bt in self.backtesty:
            lines += [prognoza.format_backtest(bt), ""]
        lines += ["III. WERDYKT", ""]
        for bt in self.backtesty:
            parts = []
            for b in prognoza.BENCHMARKS:
                c = bt.compare("MASZYNA", b, seed=self.cfg.seed)
                parts.append(f"{b}: {prognoza.verdict_of(c)} ({c['rel_gain']:+.1%})")
            lines.append(f"  L = {bt.L:.0%}, H = {bt.H}: " + "; ".join(parts))
        if any(prognoza.VIX_MODEL in bt.p for bt in self.backtesty):
            lines += ["", "  Wkład VIX — „logit σ+VIX” (sama zmienność implikowana dołożona do benchmarku):"]
            for bt in self.backtesty:
                c = bt.compare(prognoza.VIX_MODEL, "logit σ", seed=self.cfg.seed)
                m = bt.compare("MASZYNA", prognoza.VIX_MODEL, seed=self.cfg.seed)
                lines.append(f"    L = {bt.L:.0%}, H = {bt.H}: logit σ+VIX vs logit σ: {prognoza.verdict_of(c)} "
                             f"({c['rel_gain']:+.1%}, CI95 [{c['ci95'][0]:+.4f}; {c['ci95'][1]:+.4f}]);  "
                             f"MASZYNA vs logit σ+VIX: {prognoza.verdict_of(m)} ({m['rel_gain']:+.1%})")
        since = self.cfg.wrazliwosc_od
        if since and self.backtesty and self.backtesty[0].dates.min().year < since:
            lines += ["", f"  Analiza wrażliwości POST HOC (wybrana po obejrzeniu wyników rok po roku — nie jest",
                      f"  dowodem): MASZYNA vs „logit σ” tylko dla prognoz od {since} r., gdy selekcja modułów",
                      "  miała za sobą ≥ 7 lat historii:"]
            for bt in self.backtesty:
                c = bt.compare("MASZYNA", "logit σ", seed=self.cfg.seed, since=since)
                lines.append(f"    L = {bt.L:.0%}, H = {bt.H}: Δ = {c['delta_ll']:+.4f} ({c['rel_gain']:+.1%})  CI95 "
                             f"[{c['ci95'][0]:+.4f}; {c['ci95'][1]:+.4f}]  → {prognoza.verdict_of(c)}")
        lines += ["", "  Czas: " + ", ".join(f"{k} {v:.0f} s" for k, v in self.czasy.items())]
        return "\n".join(lines)

    def to_json(self) -> dict:
        w = self.wohler
        return {
            "dane": self.opis_danych,
            "wohler": {
                "mu_roczne": w.mu * TRADING_DAYS, "sigma_star": w.sigma_star,
                "progi": [{"L": r.L, "m": r.m, "ci95": list(r.ci),
                           "m_gbm": float(np.nanmean(r.m_gbm)) if r.m_gbm.size else None,
                           "awarie": r.n_failures} for r in w.rows],
                "ex_ante": {k: {"m": m, "ci95": list(ci)} for k, (m, ci) in self.ex_ante.items()},
            },
            "pole": {"forensyka": self.forensyka, "istotne_skale": self.lead_lag.summary()},
            "portfel": dataclasses.asdict(self.dywersyfikacja) if self.dywersyfikacja else None,
            "prognoza": [{"L": bt.L, "H": bt.H, "wyniki": bt.scores().reset_index().to_dict("records"),
                          "wybory": bt.choice_counts().to_dict()} for bt in self.backtesty],
            "werdykt": self.werdykt(),
        }


class Maszyna:
    """Wykonuje przebieg według `Konfiguracja`."""
    def __init__(self, cfg: Konfiguracja, log: Callable[[str], None] = print):
        self.cfg = cfg
        self.log = log
        self.czasy: dict[str, float] = {}

    def _timed(self, name: str, fn, *a, **kw):
        t0 = time.time()
        self.log(f"▸ {name} …")
        out = fn(*a, **kw)
        self.czasy[name] = time.time() - t0
        return out


    def wczytaj(self) -> tuple[dane.Panel, dict, str, np.ndarray | None]:
        c = self.cfg
        if c.csv:
            p = dane.load_csv(c.csv)
            events = dict(dane.DEFAULT_EVENTS if c.events is None else c.events)
            src = Path(c.csv).name
        else:
            p = dane.synthetic_panel(c.synth_tickers, c.synth_days, seed=c.seed)
            p, events = dane.inject_artifacts(p, seed=c.seed + 1)
            src = "panel syntetyczny"
        opis = f"Dane: {src} — {p.shape[1]} spółek × {p.shape[0]} sesji ({p.dates[0].date()} – {p.dates[-1].date()})"
        vix = None
        if c.vix_csv:
            vix = dane.load_series(c.vix_csv, p.dates)
            opis += f"; VIX: {Path(c.vix_csv).name}, pokrycie {np.isfinite(vix).mean():.1%} sesji"
        return p, events, opis, vix

    def diagnoza_wohler(self, stack: dane.SegmentStack, f: prognoza.Features):
        c = self.cfg
        res = wohler.analyze(stack, c.L_grid, c.main_L, n_boot=c.n_boot, gbm_reps=c.gbm_reps, seed=c.seed)
        eps = res.main.episodes
        rows = stack.start[eps.segment] + eps.start
        har = prognoza.har_forecast(f, 63)
        variants = {
            "σ z 60 sesji (jak w notatce)": eps.sigma_ex_ante,
            "prognoza HAR na 63 sesje": har[rows, eps.ticker],
        }
        if f.has_vix:
            variants["σ₆₀ · VIX / σ rynku (implikowana)"] = prognoza.implied_sigma(f)[rows, eps.ticker]
        ex = {}
        for name, s in variants.items():
            e = dataclasses.replace(eps, sigma_ex_ante=np.asarray(s, dtype=float))
            fit = wohler.fit_basquin(e, ex_ante=True)
            lo, hi, _ = wohler.bootstrap_m(e, max(c.n_boot // 2, 50), seed=c.seed + 7, ex_ante=True)
            ex[name] = (fit.m, (lo, hi))
        return res, ex

    def run(self) -> WynikMaszyny:
        c = self.cfg
        panel, events, opis, vix = self._timed("dane", self.wczytaj)
        self.log("  " + opis)
        seg = self._timed("segmentacja", dane.segment_panel, panel, events)
        stack = dane.stack_segments(panel, seg)
        f = self._timed("cechy", prognoza.build_features, panel, seg, vix)

        w, ex = self._timed("krzywa Wöhlera", self.diagnoza_wohler, stack, f)
        fld = self._timed("pole płynności", pole.build_field, panel, seg, estimator=c.estimator)
        ll = self._timed("lead-lag falkowy", pole.lead_lag, fld, n_surrogates=c.surrogates, seed=c.seed)
        fx = self._timed("forensyka spreadu", pole.estimator_forensics, panel, seg)
        R = portfel.complete_returns(panel.masked(seg.ids(panel.shape) >= 0).log_returns(), min_coverage=0.98)
        div = portfel.diversification(R) if R.shape[1] >= 2 and R.shape[0] > R.shape[1] else None

        bts = []
        for L, H in c.zadania:
            if panel.shape[0] - H - c.burn_in < 4 * c.refit:
                self.log(f"  pomijam zadanie L={L:.0%}, H={H}: za krótka próba na walk-forward")
                continue
            bts.append(self._timed(f"backtest L={L:.0%} H={H}", prognoza.run_backtest, f, L, H,
                                   step=c.step, refit=c.refit, burn_in=c.burn_in))

        wynik = WynikMaszyny(c, opis, seg, w, ex, fld, ll, fx, div, bts, self.czasy)
        self.zapisz(wynik)
        return wynik


    def zapisz(self, w: WynikMaszyny) -> None:
        out = Path(self.cfg.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "raport.txt").write_text(w.raport() + "\n", encoding="utf-8")
        (out / "wyniki.json").write_text(json.dumps(w.to_json(), indent=2, ensure_ascii=False, default=_json),
                                         encoding="utf-8")
        eps = w.wohler.main.episodes
        pd.DataFrame({"ticker": eps.ticker, "segment": eps.segment, "start": eps.start, "N": eps.duration,
                      "awaria": eps.failed, "sigma": eps.sigma}).to_csv(out / "epizody.csv", index=False)
        if self.cfg.figures:
            from . import wykresy
            wykresy.fig_wohler(w.wohler, out / "rys1_wohler.png")
            wykresy.fig_threshold(w.wohler, out / "rys2_prog.png")
            wykresy.fig_field(w.pole, w.lead_lag, out / "rys3_pole.png")
            if w.backtesty:
                main = min(self.cfg.glowne_zadanie, len(w.backtesty) - 1)
                wykresy.fig_backtest(w.backtesty, main, out / "rys4_prognoza.png")


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return str(o)
