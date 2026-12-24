"""The hypotheses on one sample. Research can be rerun; the holdout and the later years are scored once."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import books, exits, fatigue, guard, losses, prices, tools
from .config import (
    ALLOWED_SUM,
    CLOSE_ENOUGH,
    DATA,
    DEPTHS,
    FRONT,
    HORIZONS,
    LEVEL,
    MAIN_DEPTH,
    MARKET_MONTHS,
    MARKETS,
    NEAR,
    PAPER,
    PAUSE,
    PLANNED,
    PUBLISHED,
    RESULTS,
    SAMPLES,
    SCRAMBLED,
    SECTORS,
    SEED,
    STOPS,
    TASKS,
    TOLERATED,
    VANISHES,
    YEAR,
)
from .prices import Panel
from .stats import holm, monthly, ratio, ratio_draws, summary


def _row(r: dict[str, float], name: str = "estimate", prefix: str = "") -> dict[str, float]:
    """A bootstrap result as the columns of a table."""
    return {name: r["estimate"]} | {f"{prefix}{k}": r[k] for k in ("lo90", "hi90", "p")}


# H1: Wöhler's curve

def woehler(p: Panel, known: fatigue.Curve | None) -> tuple[pd.DataFrame, pd.DataFrame, fatigue.Curve]:
    """Share of positions that broke against the share by the curve and for a random walk, by ten levels of stress; the
    median life in every market; and the curve of this sample. Without a known curve each sector is judged by the curve
    of the others."""
    e = fatigue.lives(p)
    own = fatigue.fit(e)
    sector = p.sector[e["market"].to_numpy()]
    curves = {s: known or fatigue.fit(e[sector != s]) for s in SECTORS if (sector == s).any()}
    rows = []
    for h in HORIZONS:
        x = e[e["watched"] >= h].reset_index(drop=True)
        mine, guess = p.sector[x["market"].to_numpy()], np.empty(len(x))
        for s, curve in curves.items():
            guess[mine == s] = curve.chance(h, x.loc[mine == s, "stress"])
        t = pd.DataFrame({"stress": x["stress"], "broke_pct": 100.0 * (x["broke"] & (x["life"] <= h)),
                          "curve_pct": 100 * guess, "random_walk_pct": 100 * fatigue.random_walk_chance(x, h)})
        level = t.groupby(pd.qcut(t["stress"], 10, labels=False))
        t = level.mean().assign(stress=level["stress"].median(), positions=level.size())
        rows.append(t.rename_axis("level").reset_index().assign(sessions=h))
    levels = pd.concat(rows)[["sessions", "level", "stress", "positions", "broke_pct", "curve_pct", "random_walk_pct"]]
    whole = e[e["watched"] == fatigue.RUN_OUT].groupby(["market", "limit"])
    points = whole.agg(stress=("stress", "median"), positions=("life", "size"), broke_pct=("broke", "mean"),
                       median_life=("life", "median")).reset_index()
    points["broke_pct"] *= 100
    points.loc[points["broke_pct"] < 50, "median_life"] = np.nan        # more than half of them ran out
    points["market"] = [p.markets[j] for j in points["market"]]
    return levels, points, own


# H2: Miner's rule

def _sum(d: fatigue.Damage, rows=slice(None), columns=slice(None)) -> dict[str, float]:
    return ratio(d.damage[rows][:, columns].sum(axis=1), d.squares[rows][:, columns].sum(axis=1), null=1.0, sign=-1)


def miner(p: Panel, scrambled: list[Panel]) -> pd.DataFrame:
    """Miner's sum at failure for limits of different depth, with the drift of every market taken out and as it was, and
    what it costs to hold more in proportion to a loss, starting at the next close."""
    longs, shorts, rows = slice(0, len(p.markets)), slice(len(p.markets), None), []
    for depth in DEPTHS:
        d, raw = fatigue.miner(p.without_drift(), depth), fatigue.miner(p, depth)
        later = fatigue.miner(p, depth, delay=1)
        row = {"depth": depth, "opened": raw.opened, "broken": len(raw.broken),
               "median_life": raw.broken["life"].median(), **_row(_sum(d), "sum")}
        chance = np.array([fatigue.miner(q, depth).total for q in (scrambled if depth == MAIN_DEPTH else [])])
        if len(chance):
            row |= {"chance_mean": chance.mean(), "chance_sd": chance.std(), "p_chance": (chance <= row["sum"]).mean()}
        sides = {"longs": longs, "shorts": shorts}
        row |= {name: _sum(d, columns=k)["estimate"] for name, k in sides.items()}
        row |= _row(_sum(raw), "with_drift", "with_drift_")
        row |= {f"{name}_with_drift": _sum(raw, columns=k)["estimate"] for name, k in sides.items()}
        add = ratio(100 * later.adding.sum(axis=1), later.squares.sum(axis=1))
        rows.append(row | _row(add, "adding_costs_pct", "adding_"))
    return pd.DataFrame(rows)


def miner_by(p: Panel, span: int = 10) -> pd.DataFrame:
    """The sum at the main depth by sector and by decade, without drift."""
    d = fatigue.miner(p.without_drift(), MAIN_DEPTH)
    sector, year = np.tile(p.sector, 2), p.days[p.ends[1:]].year
    rows = [{"by": "sector", "group": s, **_row(_sum(d, columns=sector == s), "sum")} for s in SECTORS
            if (sector == s).any()]
    for first in range(year[0] // span * span, year[-1] + 1, span):
        now = (year >= first) & (year < first + span)
        if now.sum() >= 24:
            rows.append({"by": "years", "group": f"{year[now][0]}-{year[now][-1]}", **_row(_sum(d, rows=now), "sum")})
    return pd.DataFrame(rows)


# H3 to H5: after a loss

def _mean(p: Panel, e: pd.DataFrame, value, sign: int, rows=None) -> dict[str, float]:
    """Average over positions, with whole months resampled."""
    keep = np.ones(len(e), bool) if rows is None else rows
    month = e["month"].to_numpy()[keep]
    return ratio(monthly(np.asarray(value)[keep], month, p.months), monthly(np.ones(keep.sum()), month, p.months), 0.0,
                 sign)


def pace(p: Panel, e: pd.DataFrame) -> dict[str, float]:
    """The next weeks after a quick loss minus those after a slow one."""
    q, month, x = losses.quickly(e), e["month"].to_numpy(), e["after_bp"].to_numpy()
    sums = [(monthly(x[k], month[k], p.months), monthly(np.ones(k.sum()), month[k], p.months)) for k in (q, ~q)]
    return summary(x[q].mean() - x[~q].mean(), ratio_draws(*sums[0]) - ratio_draws(*sums[1]), sign=-1)


def after_loss(p: Panel, scrambled: list[Panel]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Basis points of a position at 10% volatility a year, over the sessions after the close at which a position that
    had lost could be closed."""
    e = losses.events(p)
    quick, x, everything = losses.quickly(e), e["after_bp"], np.ones(len(e), bool)
    chance = []
    for q in scrambled:
        f = losses.events(q)
        g = losses.quickly(f)
        chance.append((f["after_bp"].mean(), f.loc[g, "after_bp"].mean() - f.loc[~g, "after_bp"].mean()))
    chance, rows = np.array(chance), []

    def add(what, r, positions, by_chance=None):
        more = {} if by_chance is None or not len(chance) else {
            "p_chance": float((chance[:, by_chance] <= r["estimate"]).mean())}
        rows.append({"what": what, **_row(r), **more, "positions": int(positions)})

    add("all", _mean(p, e, x, -1), len(e), 0)
    add("quick", _mean(p, e, x, -1, quick), quick.sum())
    add("slow", _mean(p, e, x, -1, ~quick), (~quick).sum())
    add("quick minus slow", pace(p, e), len(e), 1)
    add("gain of closing, after costs", _mean(p, e, -x - e["cost_bp"], 1), len(e))
    add("beyond the trends of 1, 3 and 12 months", losses.beyond_trend(p, e), len(e))
    groups = {f"in {s}": p.sector[e["market"].to_numpy()] == s for s in SECTORS}
    groups |= {"longs": (e["side"] == 1).to_numpy(), "shorts": (e["side"] == -1).to_numpy()}
    for what, mine in groups.items():
        if (everything & mine).any():
            add(what, _mean(p, e, x, -1, mine), mine.sum())
    for size in (0.5, 1.5, 2.0):
        f = losses.events(p, loss=size)
        add(f"loss of {size:g} monthly volatilities", _mean(p, f, f["after_bp"], -1), len(f))
    for sessions in (5, 10, 42, 63):
        f = losses.events(p, pause=sessions)
        add(f"over {sessions} sessions", _mean(p, f, f["after_bp"], -1), len(f))
    return pd.DataFrame(rows), losses.paths(p, e)


# H6: the other tools

def bridge(f: pd.DataFrame, fitted: pd.DataFrame | None) -> pd.DataFrame:
    """Gain in log loss of volatility and one tool over volatility alone, in per cent, for both tasks and on average."""
    months, found = f["month_no"].max() + 1, {}
    for task in TASKS:
        chance, broke = tools.chances(f, task, fitted), f[task].to_numpy()
        lost = {t: monthly(tools.log_loss(c, broke), f["month_no"], months) for t, c in chance.items()}
        base = lost.pop("volatility")
        for tool, x in lost.items():
            gain = 100 * (base - x)
            found.setdefault(tool, []).append((gain.sum() / base.sum(), ratio_draws(gain, base)))
    rows = []
    for tool, parts in found.items():
        row = {"tool": tool, **_row(summary(np.mean([v for v, _ in parts]), np.mean([d for _, d in parts], axis=0)),
                                    "gain_pct")}
        for task, (value, draws) in zip(TASKS, parts, strict=True):
            row |= _row(summary(value, draws), task, f"{task}, ")
        rows.append(row)
    t = pd.DataFrame(rows)
    one = t["tool"].isin(tools.TOOLS)
    t.loc[one, "p_holm"] = holm(t.loc[one, "p"])
    return t


def swing(f: pd.DataFrame, fitted: pd.DataFrame | None, cuts: np.ndarray) -> pd.DataFrame:
    """Failures beyond what volatility explains, for markets that swing slowly, normally and fast around their mean."""
    group, months, rows = np.digitize(f["frequency"], cuts), f["month_no"].max() + 1, []
    for task in TASKS:
        chance = tools.chances(f, task, fitted)["volatility"]
        gap = 100 * (f[task].to_numpy() - chance)
        for k, name in enumerate(("slow", "middle", "fast")):
            mine = group == k
            month = f.loc[mine, "month_no"]
            r = ratio(monthly(gap[mine], month, months), monthly(np.ones(mine.sum()), month, months))
            rows.append({"task": task, "swing": name, "positions": int(mine.sum()),
                         "broke_pct": 100 * f.loc[mine, task].mean(), "by_volatility_pct": 100 * chance[mine].mean(),
                         "beyond_pp": r["estimate"], "lo90": r["lo90"], "hi90": r["hi90"]})
    return pd.DataFrame(rows)


# Everything on one sample

def coverage(p: Panel) -> pd.DataFrame:
    """What the sample holds of each market."""
    rows = []
    for j, m in enumerate(p.markets):
        r, live, locked = p.r[p.first:, j], p.live[p.ends[:-1], j], p.locked[p.first:, j]
        if live.any():
            seen = np.isfinite(r) | locked
            rows.append({"market": m, "name": MARKETS[m].name, "sector": MARKETS[m].sector,
                         "from": p.days[p.ends[np.argmax(live)]].date(), "months": int(live.sum()),
                         "sessions": int(seen.sum()), "at_limit_pct": 100 * locked.sum() / seen.sum(),
                         "vol_pct": 100 * np.nanstd(r) * np.sqrt(YEAR)})
    return pd.DataFrame(rows)


def robustness(p: Panel, others: dict[str, Panel]) -> pd.DataFrame:
    """H2 to H5a under other choices."""
    versions = {"main": p, **others} | {f"without {s}": p.only(p.sector != s) for s in SECTORS}
    rows = []
    for name, q in versions.items():
        e = losses.events(q)
        rows.append({"version": name, "markets": len(q.markets), "months": q.months,
                     **_row(_sum(fatigue.miner(q.without_drift(), MAIN_DEPTH)), "sum", "sum_"),
                     **_row(_mean(q, e, e["after_bp"], -1), "after_bp", "after_"),
                     **_row(pace(q, e), "quick_minus_slow_bp", "quick_minus_slow_"),
                     **_row(_mean(q, e, -e["after_bp"] - e["cost_bp"], 1), "closing_net_bp", "closing_net_")})
    return pd.DataFrame(rows)


def compute(p: Panel, known: dict | None, others: dict[str, Panel]) -> dict[str, pd.DataFrame]:
    """Every table of one sample; ``known`` holds what was fitted on the research sample."""
    rng = np.random.default_rng(SEED)
    scrambled = [p.scrambled(rng) for _ in range(SCRAMBLED)]
    levels, points, own = woehler(p, known and known["curve"])
    t = {"coverage": coverage(p), "stress": levels, "markets": points,
         "curve": pd.DataFrame([{"a": own.a, "m": own.m, "scatter": own.scatter}]),
         "miner": miner(p, scrambled), "miner_by": miner_by(p)}
    t["after_loss"], t["after_loss_path"] = after_loss(p, scrambled)
    f = tools.specimens(p)
    fitted = known and known["models"]
    cuts = known["cuts"] if known else f["frequency"].quantile([1 / 3, 2 / 3]).to_numpy()
    t["tools"], t["swing"] = bridge(f, fitted), swing(f, fitted, cuts)
    if known is None:
        t["tool_models"], t["tool_cuts"] = tools.models(f), pd.DataFrame({"frequency": cuts})
    returns = books.daily(p)
    if p.carry is None:
        returns = returns.drop(columns="carry")
    t["books"], t["book_design"] = books.character(returns), books.design(returns)
    draws = books.design_draws(returns)
    t["book_design_intervals"] = pd.DataFrame([
        {"design": name, "lo90": np.quantile(d, 0.05), "hi90": np.quantile(d, 0.95)}
        for name, d in zip(("plain", "allowed"), draws.T, strict=True)])
    t["book_lives"] = books.lives(returns)
    t["book_policies"] = books.policies(returns["trend"].dropna().to_numpy())
    if p.carry is not None:
        t["exits"] = exits.table(p)
    t["robustness"] = robustness(p, others)
    t["verdicts"] = verdicts(t)
    return t


# Verdicts

def _verdict(value: float, null: float, sign: int, passed: bool) -> str:
    return "holds" if passed else "right sign, not proven" if sign * value > sign * null else "wrong sign"


def verdicts(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One line per hypothesis, by the rules that were fixed before the holdout was scored."""
    rows = []

    def add(name, what, unit, value, passed, null=0.0, sign=1, **more):
        rows.append({"hypothesis": name, "what": what, "estimate": value, "unit": unit, **more,
                     "verdict": _verdict(value, null, sign, passed)})

    for h, x in t["stress"].groupby("sessions"):
        gap, walk = ((x["broke_pct"] - x[c]).abs().mean() for c in ("curve_pct", "random_walk_pct"))
        add("H1", f"Wöhler: the curve tells how many positions break within {h} sessions", "pp, mean error", gap,
            gap <= CLOSE_ENOUGH and gap < walk, walk, -1, compared_with=walk)
    r = t["miner"].set_index("depth").loc[MAIN_DEPTH]
    add("H2", "Miner: positions break before the damage adds up", "damage sum", r["sum"], r["p"] < LEVEL, 1.0, -1,
        lo90=r["lo90"], hi90=r["hi90"], p=r["p"], p_chance=r.get("p_chance"), compared_with=1.0)
    a = t["after_loss"].set_index("what")
    for name, key, what, sign in (
            ("H3", "all", "a position that has lost goes on losing", -1),
            ("H4", "quick minus slow", "after a quick loss more than after a slow one", -1),
            ("H5a", "gain of closing, after costs", "closing it for a month pays after costs", 1),
            ("H5b", "beyond the trends of 1, 3 and 12 months", "the loss says more than the trend", -1)):
        r = a.loc[key]
        passed = r["lo90"] > 0 if name == "H5a" else r["p"] < LEVEL
        add(name, what, f"bp in {PAUSE} sessions", r["estimate"], passed, 0.0, sign, lo90=r["lo90"], hi90=r["hi90"],
            p=r["p"], p_chance=r.get("p_chance"))
    for r in t["tools"].dropna(subset="p_holm").itertuples():
        add("H6", f"{r.tool} says more than volatility", "% of log loss", r.gain_pct, r.p_holm < LEVEL, lo90=r.lo90,
            hi90=r.hi90, p=r.p_holm)
    d, i = t["book_design"].groupby("allowed_sum")["real_pct"].mean(), t["book_design_intervals"].set_index("design")
    real, plain, plan = d[ALLOWED_SUM], d[1.0], 100 * PLANNED
    good = real <= 100 * TOLERATED and abs(real - plan) < abs(plain - plan)
    add("H7", f"books sized with a damage sum of {ALLOWED_SUM} reach their limit about as often as planned",
        f"% of years, plan {plan:.0f}", real, good, plain, -1, lo90=i.loc["allowed", "lo90"],
        hi90=i.loc["allowed", "hi90"], compared_with=plain)
    columns = ["hypothesis", "what", "estimate", "unit", "lo90", "hi90", "p", "p_chance", "compared_with", "verdict"]
    return pd.DataFrame(rows).reindex(columns=columns)


def exit_verdicts(t: pd.DataFrame) -> pd.DataFrame:
    """H8: how much of the gain of the tightest stop goes once the exit is booked at the next close, and whether books
    drawn by lot gain as much at the price of the stop."""
    g, stop, rows = t.set_index(["book", "stop", "exit"])["gain_pp"], STOPS[0], []
    lot = g["drawn by lot", stop, "at the stop"]
    for name in ("momentum", "carry"):
        full = g[name, stop, "at the stop"]
        gone = 1 - g[name, stop, "next close"] / full
        good = gone >= VANISHES and abs(lot - full) <= NEAR
        rows.append({"hypothesis": "H8", "what": f"{name}: the gain of a stop of {stop:.0%} is the price of the exit",
                     "estimate": 100 * gone, "unit": "% of the gain gone at the next close",
                     "gain_at_the_stop_pp": full, "drawn_by_lot_pp": lot, "published_pp": PUBLISHED[name, stop],
                     "verdict": "holds" if good else "does not hold"})
    return pd.DataFrame(rows)


def power(v: pd.DataFrame, market_months: int) -> pd.DataFrame:
    """Chance that a test passes on the other samples if the effect is as large as here."""
    rows = []
    for r in v.dropna(subset=["lo90", "p"]).itertuples():
        t = (r.estimate - (1.0 if r.hypothesis == "H2" else 0.0)) / ((r.hi90 - r.lo90) / 3.29)
        if r.verdict != "wrong sign":
            level = LEVEL / len(tools.TOOLS) if r.hypothesis == "H6" else LEVEL
            rows.append({"hypothesis": r.hypothesis, "what": r.what, "t_here": t, "market_months": market_months}
                        | {f"chance_{name}": norm.cdf(abs(t) * np.sqrt(new / market_months) - norm.ppf(1 - level))
                           for name, new in MARKET_MONTHS.items()})
    return pd.DataFrame(rows)


def together(research: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Both samples side by side, and their average weighted by precision. The research sample shaped the tests, so the
    average flatters them."""
    rows = []
    for a, b in zip(research.itertuples(), holdout.itertuples(), strict=True):
        if a.hypothesis in ("H1", "H7"):
            continue
        se = np.array([(r.hi90 - r.lo90) / 3.29 for r in (a, b)])
        both, null = np.average([a.estimate, b.estimate], weights=1 / se**2), 1.0 if a.hypothesis == "H2" else 0.0
        rows.append({"hypothesis": a.hypothesis, "what": a.what, "unit": a.unit, "research": a.estimate,
                     "holdout": b.estimate, "t_of_the_change": (b.estimate - a.estimate) / np.hypot(*se), "both": both,
                     "t_of_both": (both - null) * np.sqrt((1 / se**2).sum())})
    return pd.DataFrame(rows)


# Runs

def frozen(results: Path = RESULTS) -> dict:
    """What the research run left for the other samples: the curve, the models of the tools, the cuts of the swing."""
    folder = results / "research"
    c = pd.read_csv(folder / "curve.csv").iloc[0]
    return {"curve": fatigue.Curve(c["a"], c["m"], c["scatter"]), "models": pd.read_csv(folder / "tool_models.csv"),
            "cuts": pd.read_csv(folder / "tool_cuts.csv")["frequency"].to_numpy()}


def _write(tables: dict[str, pd.DataFrame], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    return out


SECOND_SOURCE = ("verdicts", "coverage", "stress", "miner", "after_loss", "tools", "swing", "book_design")


def run(sample: str, force: bool = False, reason: str = "", folder: Path = DATA) -> Path:
    """One sample: prices contract by contract, and the front contracts of Yahoo as a second source where they reach."""
    guard.require_unscored(sample, force)
    known = None if sample == "research" else frozen()
    p = prices.by_contract(SAMPLES[sample], folder)
    others = {"closes at the daily limit count": prices.by_contract(SAMPLES[sample], folder, limits=False)}
    if sample in FRONT:
        others["front contracts of Yahoo"] = prices.at_yahoo(FRONT[sample], folder)
    tables = compute(p, known, others)
    if sample in FRONT:
        second = compute(others["front contracts of Yahoo"], known, {})
        _write({name: second[name] for name in SECOND_SOURCE}, RESULTS / sample / "yahoo")
    if sample == "research":
        tables["power"] = power(tables["verdicts"], int(p.live[p.ends[:-1]].sum()))
    if sample == "holdout":
        tables["both_samples"] = together(pd.read_csv(RESULTS / "research" / "verdicts.csv"), tables["verdicts"])
    out = _write(tables, RESULTS / sample)
    guard.mark_scored(sample, note=reason)
    return out


def paper(folder: Path = DATA) -> Path:
    """H8 on the years of Fan and Zhang (2024). They contain the holdout, so they come after it."""
    for sample in ("holdout", "later"):
        guard.require_scored(sample)
    t = exits.table(prices.by_contract(PAPER, folder))
    t["published_pp"] = [PUBLISHED.get((b, s)) if e == "at the stop" else None
                         for b, s, e in zip(t["book"], t["stop"], t["exit"], strict=True)]
    return _write({"exits": t, "verdicts": exit_verdicts(t)}, RESULTS / "paper")
