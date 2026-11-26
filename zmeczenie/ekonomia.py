"""Znaczenie ekonomiczne prognoz: proste reguły ograniczania ryzyka w portfelu równych wag.

Co `step` sesji portfel wyklucza spółki o najwyższym p̂ i trzyma za nie gotówkę (koszt 10 pb od obrotu).
Reguły i test główny zarejestrowano przed uruchomieniem (`wyniki_ekonomia/rejestracja.txt`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .prognoza import Backtest, Features
from .szukanie import WINNER

Array = NDArray[np.float64]

HOLD_ALL = "trzymaj wszystko"
BENCH = "logit σ"
BEST_SIMPLE = "najlepsza prosta zmienność"
MODELS = (BENCH, "HAR-RV z zakresem", BEST_SIMPLE, WINNER, "najlepsza + S_w")
RULES: dict[str, tuple[str, float]] = {
    "odcięcie 20%": ("cut", 0.20),
    "próg czasowy": ("time", 0.80),
    "odcięcie 10%": ("cut", 0.10),
    "odcięcie 30%": ("cut", 0.30),
}
PRIMARY_RULES = ("odcięcie 20%", "próg czasowy")
PRIMARY_TASK = (0.10, 21)
PRIMARY_LEVEL = 1 - 0.05 / len(PRIMARY_RULES)
COST = 0.0010
BLOCK_DAYS = 63
WARM_REBAL = 52
ANN = 252


@dataclass
class Grid:
    """Prognozy backtestu ułożone w macierz (dzień prognozy × spółka)."""
    origins: NDArray[np.int64]
    universe: NDArray[np.bool_]
    y: Array
    p: dict[str, Array]


def to_grid(bt: Backtest, K: int) -> Grid:
    """Przekształca `Backtest` (wiersze dzień–spółka) w `Grid`."""
    if bt.stock is None:
        raise ValueError("Backtest bez numerów spółek (pole `stock`).")
    origins, j = np.unique(bt.origin, return_inverse=True)
    U = np.zeros((origins.size, K), bool)
    U[j, bt.stock] = True

    def mat(v: Array) -> Array:
        out = np.full((origins.size, K), np.nan)
        out[j, bt.stock] = v
        return out

    return Grid(origins, U, mat(bt.y), {m: mat(v) for m, v in bt.p.items()})


def held_mask(g: Grid, model: str, kind: str, q: float) -> NDArray[np.bool_]:
    """Które spółki są trzymane w każdym dniu przebudowy.

    `cut`: wyklucza ułamek q spółek o najwyższym p̂ (ekspozycja stała). `time`: wyklucza spółkę, gdy jej p̂
    przekracza kwantyl q wszystkich *wcześniejszych* prognoz modelu (ekspozycja spada w okresach burzliwych).
    """
    if model == HOLD_ALL:
        return g.universe.copy()
    p = g.p[model]
    if kind == "cut":
        n_ex = np.rint(q * g.universe.sum(axis=1)).astype(int)
        score = np.where(g.universe, p, -np.inf)
        order = np.argsort(-score, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(p.shape[1]), p.shape), axis=1)
        return g.universe & (rank >= n_ex[:, None])
    if kind == "time":
        held = g.universe.copy()
        flat = [p[j][g.universe[j]] for j in range(len(g.origins))]
        past = np.empty(0)
        for j in range(1, len(g.origins)):
            past = np.concatenate([past, flat[j - 1]])
            held[j] &= ~(p[j] > np.quantile(past, q))
        return held
    raise ValueError(kind)


@dataclass
class Portfolio:
    """Dzienne zwroty brutto i netto portfela, ekspozycja i obrót w dniach przebudowy."""
    day_j: NDArray[np.int64]
    gross: Array
    net: Array
    exposure: Array
    traded: Array


def portfolio(g: Grid, held: NDArray[np.bool_], R: Array, step: int, cost: float = COST) -> Portfolio:
    """Zwroty portfela reguły: równe wagi trzymanych spółek, gotówka za wykluczone, koszt od obrotu w dniu przebudowy."""
    T, K = R.shape
    W = held / np.maximum(g.universe.sum(axis=1), 1)[:, None]
    traded = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, K)))).sum(axis=1)
    nxt = np.append(g.origins[1:], g.origins[-1] + step)
    ends = np.minimum(np.minimum(nxt, g.origins + step), T - 1)
    lens = np.maximum(ends - g.origins, 0)
    day_j = np.repeat(np.arange(g.origins.size), lens)
    days = np.concatenate([np.arange(o + 1, e + 1) for o, e in zip(g.origins, ends)])
    gross = (W[day_j] * np.nan_to_num(R[days])).sum(axis=1)
    first = np.r_[True, day_j[1:] != day_j[:-1]]
    net = gross - cost * np.where(first, traded[day_j], 0.0)
    return Portfolio(day_j, gross, net, W.sum(axis=1)[day_j], traded)


def sharpe(x: Array, axis: int = -1) -> Array:
    """Roczny wskaźnik Sharpe'a (zwroty dzienne, 252 sesje)."""
    return x.mean(axis=axis) / x.std(axis=axis, ddof=1) * np.sqrt(ANN)


def max_drawdown(x: Array) -> float:
    """Maksymalne obsunięcie skumulowanej wartości portfela."""
    w = np.cumprod(1.0 + x)
    return float(np.max(1.0 - w / np.maximum.accumulate(w)))


def _boot_idx(n: int, block: int, n_boot: int, rng: np.random.Generator) -> NDArray[np.int64]:
    block = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    return (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def sharpe_diff(a: Array, b: Array, block: int = BLOCK_DAYS, n_boot: int = 2000, seed: int = 0,
                level: float = 0.95) -> tuple[float, tuple[float, float]]:
    """Różnica Sharpe'a dwóch strategii z przedziałem z bootstrapu blokowego po dniach (wspólne losowania)."""
    rng = np.random.default_rng(seed)
    out = []
    for chunk in np.array_split(np.arange(n_boot), 4):
        idx = _boot_idx(a.size, block, chunk.size, rng)
        out.append(sharpe(a[idx]) - sharpe(b[idx]))
    d = np.concatenate(out)
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return float(sharpe(a) - sharpe(b)), (float(lo), float(hi))


def ratio_diff(e_a: Array, e_b: Array, n: Array, block: int, n_boot: int = 2000, seed: int = 0,
               level: float = 0.95) -> tuple[float, tuple[float, float]]:
    """Różnica udziałów (np. unikniętych obsunięć) z przedziałem z bootstrapu blokowego."""
    rng = np.random.default_rng(seed)
    idx = _boot_idx(n.size, block, n_boot, rng)
    d = (e_a[idx].sum(axis=1) - e_b[idx].sum(axis=1)) / np.maximum(n[idx].sum(axis=1), 1e-12)
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return float((e_a.sum() - e_b.sum()) / n.sum()), (float(lo), float(hi))


@dataclass
class RuleResult:
    """Wyniki wszystkich reguł i modeli dla jednego zbioru i zadania."""
    L: float
    H: int
    step: int
    period: tuple[pd.Timestamp, pd.Timestamp]
    n_rebal: int
    n_days: int
    table: pd.DataFrame
    net: dict[tuple[str, str], Array]
    gross: dict[tuple[str, str], Array]
    avoided: dict[tuple[str, str], Array]
    events: Array

    def compare(self, rule: str, model: str, against: str, level: float = 0.95) -> dict:
        ds, ci_s = sharpe_diff(self.net[rule, model], self.net[rule, against], level=level)
        blk = max(1, BLOCK_DAYS // self.step)
        da, ci_a = ratio_diff(self.avoided[rule, model], self.avoided[rule, against], self.events, blk, level=level)
        t = self.table
        d_ret = t.loc[(rule, model), "zwrot_brutto"] - t.loc[(rule, against), "zwrot_brutto"]
        d_trd = t.loc[(rule, model), "obrot"] - t.loc[(rule, against), "obrot"]
        return dict(rule=rule, model=model, against=against, level=level, d_sharpe=ds, ci_sharpe=ci_s,
                    d_avoided=da, ci_avoided=ci_a, d_ret_gross=d_ret, d_turnover=d_trd,
                    breakeven_cost=_breakeven(d_ret, d_trd))


def _breakeven(d_ret: float, d_turnover: float) -> float:
    """Koszt transakcyjny, przy którym przewaga brutto znika."""
    if d_ret <= 0:
        return 0.0
    if d_turnover <= 0:
        return np.inf
    return d_ret / (2.0 * d_turnover)


def evaluate_rules(bt: Backtest, f: Features, *, rules: dict[str, tuple[str, float]] = RULES,
                   models: tuple[str, ...] = MODELS, cost: float = COST, warm: int = WARM_REBAL) -> RuleResult:
    """Ocena wszystkich reguł × modeli: uniknięte obsunięcia, Sharpe netto, maks. obsunięcie, obrót."""
    T, K = f.r.shape
    g = to_grid(bt, K)
    R = np.expm1(f.r)
    ev = np.arange(g.origins.size) >= warm
    events = np.nansum(np.where(g.universe, g.y, 0.0), axis=1)[ev]
    rows, net, gross, avoided = [], {}, {}, {}
    for rule, (kind, q) in rules.items():
        for m in (HOLD_ALL,) + tuple(models):
            held = held_mask(g, m, kind, q)
            pf = portfolio(g, held, R, bt.step, cost)
            d = pf.day_j >= warm
            years = d.sum() / ANN
            ex = g.universe & ~held
            e = np.nansum(np.where(ex, g.y, 0.0), axis=1)[ev]
            net[rule, m], gross[rule, m], avoided[rule, m] = pf.net[d], pf.gross[d], e
            share_ex = ex[ev].sum() / g.universe[ev].sum()
            av = e.sum() / events.sum()
            rows.append(dict(regula=rule, model=m, ekspozycja=pf.exposure[d].mean(), wykluczone=share_ex,
                             unikniete=av, lift=av / share_ex if share_ex > 0 else np.nan,
                             zwrot_brutto=pf.gross[d].mean() * ANN, zwrot=pf.net[d].mean() * ANN,
                             zmiennosc=pf.net[d].std(ddof=1) * np.sqrt(ANN),
                             sharpe_brutto=float(sharpe(pf.gross[d])), sharpe=float(sharpe(pf.net[d])),
                             maks_obsuniecie=max_drawdown(pf.net[d]),
                             obrot=pf.traded[warm:].sum() / 2.0 / years))
    first_day = g.origins[warm] + 1
    return RuleResult(L=bt.L, H=bt.H, step=bt.step, period=(f.dates[first_day], f.dates[min(g.origins[-1] + bt.step, T - 1)]),
                      n_rebal=int(ev.sum()), n_days=int(next(iter(net.values())).size),
                      table=pd.DataFrame(rows).set_index(["regula", "model"]), net=net, gross=gross,
                      avoided=avoided, events=events)


def primary_test(res: RuleResult, against: str = BENCH) -> tuple[bool, list[dict]]:
    """Test główny z rejestracji: Δ Sharpe netto zwycięzcy wobec `against` w obu regułach głównych, przedziały 97,5% (Bonferroni); przechodzi przy ≥ 1 istotnej wygranej i braku istotnej przegranej."""
    cs = [res.compare(r, WINNER, against, level=PRIMARY_LEVEL) for r in PRIMARY_RULES]
    wins = sum(c["ci_sharpe"][0] > 0 for c in cs)
    losses = sum(c["ci_sharpe"][1] < 0 for c in cs)
    return wins >= 1 and losses == 0, cs


def _fmt_ci(ci: tuple[float, float], fmt: str) -> str:
    return f"[{format(ci[0], fmt)}; {format(ci[1], fmt)}]"


def _sig(ci: tuple[float, float]) -> str:
    return "> 0" if ci[0] > 0 else ("< 0" if ci[1] < 0 else "obejmuje 0")


def _be(c: dict) -> str:
    b = c["breakeven_cost"]
    if b == 0.0:
        return "brak przewagi brutto"
    if np.isinf(b):
        return "∞ (przewaga przy mniejszym obrocie)"
    return f"{b * 1e4:.1f} pb"


def format_table(res: RuleResult, rule: str) -> list[str]:
    t = res.table.loc[rule]
    lines = [f"   {'model':<28}{'ekspoz.':>8}{'unikn.':>8}{'lift':>6}{'zwrot':>8}{'zmienn.':>9}"
             f"{'Sharpe':>8}{'brutto':>8}{'maks. obs.':>11}{'obrót/r':>9}"]
    for m, r in t.iterrows():
        lift = "—" if not np.isfinite(r.lift) else f"{r.lift:.2f}"
        lines.append(f"   {m:<28}{r.ekspozycja:>8.0%}{r.unikniete:>8.1%}{lift:>6}{r.zwrot:>8.1%}{r.zmiennosc:>9.1%}"
                     f"{r.sharpe:>8.3f}{r.sharpe_brutto:>8.3f}{r.maks_obsuniecie:>11.1%}{r.obrot:>9.2f}")
    return lines


def format_comparison(c: dict) -> str:
    pct = c["level"] * 100
    return (f"   Δ „{c['model']}” − „{c['against']}”: Sharpe netto {c['d_sharpe']:+.3f} "
            f"{_fmt_ci(c['ci_sharpe'], '+.3f')} {_sig(c['ci_sharpe'])}; uniknięte obsunięcia {c['d_avoided'] * 100:+.2f} pp "
            f"{_fmt_ci(tuple(x * 100 for x in c['ci_avoided']), '+.2f')} {_sig(c['ci_avoided'])} (CI {pct:.1f}%); "
            f"koszt progowy: {_be(c)}")


def format_report(sets: dict[str, list[RuleResult]]) -> tuple[str, dict]:
    lines = ["ZNACZENIE EKONOMICZNE: PROSTA REGUŁA OGRANICZANIA RYZYKA",
             "Rejestracja (przed uruchomieniem): wyniki_ekonomia/rejestracja.txt",
             f"Koszt {COST * 1e4:.0f} pb od wartości transakcji; rf = 0; rebalans co 5 sesji; wykluczona spółka → gotówka.",
             "Kolumny: ekspoz. — średni udział zainwestowany; unikn. — odsetek zdarzeń (obsunięć ≥ L w H sesji)",
             "przypadających na wykluczone pozycje; lift — unikn./udział wykluczonych pozycji (los = 1); zwrot, zmienn.,",
             "Sharpe — netto, rocznie; brutto — Sharpe przed kosztami; obrót/r — obrót jednostronny w roku.", ""]
    verdicts: dict = {}
    hold_label = next((k for k in sets if k.startswith("potwierdz")), None)
    if hold_label is not None:
        res = next(r for r in sets[hold_label] if (r.L, r.H) == PRIMARY_TASK)
        lines += [f"=== TEST GŁÓWNY: zbiór {hold_label}, L = {res.L:.0%}, H = {res.H}, CI {PRIMARY_LEVEL:.1%} "
                  f"(Bonferroni na 2 reguły) ==="]
        for against in (BENCH, BEST_SIMPLE):
            ok, cs = primary_test(res, against)
            verdicts[against] = dict(znaczenie=ok, porownania=cs)
            for c in cs:
                lines.append(f"   [{c['rule']}] Δ Sharpe netto „{WINNER}” − „{against}”: {c['d_sharpe']:+.3f} "
                             f"{_fmt_ci(c['ci_sharpe'], '+.3f')} {_sig(c['ci_sharpe'])}")
            lines.append(f"   → wobec „{against}”: {'ZNACZENIE EKONOMICZNE' if ok else 'brak istotnej różnicy ekonomicznej'}")
        lines.append("")
    for label, results in sets.items():
        for res in results:
            lines.append(f"=== Zbiór {label}: L = {res.L:.0%}, H = {res.H} — {res.period[0]:%Y-%m} … {res.period[1]:%Y-%m}, "
                         f"{res.n_rebal} rebalansów, {res.n_days} dni ===")
            for rule in RULES:
                kind, q = RULES[rule]
                desc = f"stała ekspozycja {1 - q:.0%}" if kind == "cut" else "próg = 80. percentyl własnych prognoz z przeszłości"
                lines += ["", f"  {rule} ({desc})"] + format_table(res, rule)
                for against in (BENCH, BEST_SIMPLE):
                    lines.append(format_comparison(res.compare(rule, WINNER, against)))
                lines.append(format_comparison(res.compare(rule, "najlepsza + S_w", BEST_SIMPLE)))
            lines.append("")
    return "\n".join(lines), verdicts


def to_json(sets: dict[str, list[RuleResult]], verdicts: dict) -> dict:
    out = {"werdykt_glowny": verdicts, "zbiory": {}}
    for label, results in sets.items():
        out["zbiory"][label] = [dict(L=r.L, H=r.H, okres=[str(r.period[0].date()), str(r.period[1].date())],
                                     tabela=r.table.reset_index().to_dict("records")) for r in results]
    return out
