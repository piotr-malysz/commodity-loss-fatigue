"""The figures of the study, from the tables in results/."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import guard
from .config import BOOK_LIMIT, FIGURES, LIMITS, MAIN_DEPTH, RESULTS, RUN_OUT, SAMPLES, STOPS
from .fatigue import Curve
from .theory import MEDIAN, effective_depth, expected_life

INK, INK_SECONDARY, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, QUIET = "#2a78d6", "#eb6834", "#a3a19a"
DPI = 160
COLORS = {"research": BLUE, "holdout": ORANGE}
MINUS = "\N{MINUS SIGN}"


def _axes(width: float, height: float, columns: int = 1, grid: str = "y", **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, columns, figsize=(width, height), facecolor=SURFACE, layout="constrained", **kwargs)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    return fig, axes


def _save(fig, name: str) -> Path:
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI)
    plt.close(fig)
    return FIGURES / name


def _scored() -> list[str]:
    return ["research", *(s for s in ("holdout",) if guard.marker(s).exists())]


def _years(sample: str) -> str:
    s = SAMPLES[sample]
    return f"{s.start[:4]} to {s.end[:4]}"


def _read(sample: str, name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / sample / f"{name}.csv")


def _signed(v: float, digits: int = 0) -> str:
    return f"{v:+.{digits}f}".replace("-", MINUS)


def woehler(samples: list[str]) -> Path:
    """The S-N curve: stress against the life of the median position, one dot for a market and a limit."""
    fig, ax = _axes(9, 5.4, grid="both")
    c = _read("research", "curve").iloc[0]
    curve = Curve(c["a"], c["m"], c["scatter"])
    s = np.geomspace(0.035, 1.0, 200)
    ax.fill_betweenx(s, curve.life(s, 0.25), curve.life(s, 0.75), color=QUIET, alpha=0.18, linewidth=0)
    ax.plot(curve.life(s), s, color=INK, linewidth=2)
    walk = MEDIAN * expected_life(s, effective_depth(1.0, s))
    ax.plot(walk, s, color=INK_SECONDARY, linewidth=1.4, linestyle=(0, (5, 3)))
    for sample in samples:
        d = _read(sample, "markets")
        known = d["median_life"].notna()
        ax.scatter(d.loc[known, "median_life"], d.loc[known, "stress"], s=26, color=COLORS[sample], edgecolor=SURFACE,
                   linewidth=0.8, zorder=3, label=f"{_years(sample)}")
        ax.scatter(np.full((~known).sum(), RUN_OUT * 1.06), d.loc[~known, "stress"], s=30, marker=">",
                   facecolor="none", edgecolor=COLORS[sample], linewidth=1.1, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.6, 330)
    ax.set_ylim(0.035, 0.95)
    ax.set_xticks([2, 5, 10, 21, 63, 126, 252], ["2", "5", "10", "21", "63", "126", "252"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_xlabel("sessions until half of the positions were broken", fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylabel("stress: daily volatility / loss limit", fontsize=9.5, color=INK_SECONDARY)
    ax.annotate(f"fitted curve, slope {curve.m:.2f}", (curve.life(0.62), 0.62), xytext=(12, 4), color=INK, fontsize=9,
                textcoords="offset points")
    at = MEDIAN * float(expected_life(0.075, effective_depth(1.0, 0.075)))
    ax.annotate("random walk,\nslope 2", (at, 0.075), xytext=(-10, -12), textcoords="offset points", ha="right",
                va="top", fontsize=9, color=INK)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    limits = ", ".join(f"{100 * x:.0f}" for x in LIMITS[:-1]) + f" and {100 * LIMITS[-1]:.0f}%"
    ax.set_title(f"Woehler curve of commodity positions: every market with loss limits of {limits}", loc="left",
                 fontsize=11, color=INK)
    return _save(fig, "woehler.png")


def miner(samples: list[str]) -> Path:
    """Miner's sum at failure: by the depth of the limit, by decade and by sector."""
    parts = []
    for sample in samples:
        d = _read(sample, "miner_by")
        parts.append(d[d["by"] == "years"].assign(sample=sample))
    years = pd.concat(parts).sort_values("group")
    years["label"] = years["group"].str.replace("-", " to ")
    rows = [("", None)]
    for sample in samples:
        r = _read(sample, "miner").set_index("depth").loc[MAIN_DEPTH]
        rows.append((f"{_years(sample)}, all", (r["sum"], r["lo90"], r["hi90"], COLORS[sample], 70)))
    rows += [(r.label, (r.sum, r.lo90, r.hi90, COLORS[r.sample], 34)) for r in
             years.rename(columns={"sum": "sum_"}).assign(sum=lambda x: x["sum_"]).itertuples()]
    chance = _read(samples[-1], "miner").set_index("depth").loc[MAIN_DEPTH]
    fig, ax = _axes(9, 0.42 * len(rows) + 1.3, grid="x")
    ax.axvspan(1 - 1.645 * chance["chance_sd"], 1 + 1.645 * chance["chance_sd"], color=QUIET, alpha=0.18, linewidth=0)
    ax.axvline(1, color=INK_SECONDARY, linewidth=0.9)
    for k, (_, v) in enumerate(rows):
        if v:
            ax.plot(v[1:3], [k, k], color=v[3], linewidth=2, solid_capstyle="round")
            ax.scatter(v[0], k, s=v[4], color=v[3], edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.annotate(f"{v[0]:.2f}", (v[0], k), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                        color=INK)
    ax.set_yticks(range(1, len(rows)), [name for name, _ in rows[1:]], color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.2)
    ax.text(1, 0.1, "no memory: 1", ha="center", va="center", fontsize=9, color=INK_SECONDARY, backgroundcolor=SURFACE)
    ax.text(0.995, 0.02, "right of 1: losses heal", transform=ax.transAxes, ha="right", fontsize=9, color=INK_SECONDARY)
    ax.text(0.005, 0.02, "left of 1: losses feed on themselves", transform=ax.transAxes, fontsize=9,
            color=INK_SECONDARY)
    ax.set_title(f"Miner's sum of positions that broke at {MAIN_DEPTH:g} monthly volatilities, with 90% intervals",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "miner.png")


def after_loss(samples: list[str]) -> Path:
    """What positions earned after they had lost a month's volatility, by how fast they had lost it."""
    fig, axes = _axes(9, 3.9, len(samples), sharey=True)
    for ax, sample in zip(np.atleast_1d(axes), samples, strict=True):
        d = _read(sample, "after_loss_path")
        for name, color, label in (("slow", QUIET, "slow loss"), ("quick", COLORS[sample], "quick loss")):
            ax.plot(d["sessions"], d[name], color=color, linewidth=2.2, solid_joinstyle="round")
            ax.annotate(f"{label}: {_signed(d[name].iloc[-1])} bp", (d["sessions"].iloc[-1], d[name].iloc[-1]),
                        xytext=(-2, 7), textcoords="offset points", ha="right", va="bottom", fontsize=9, color=INK)
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        ax.set_xticks([0, 21, 42, 63])
        ax.set_xlim(0, 63)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} bp".replace("-", MINUS))
        ax.set_xlabel("sessions after the close at which it could be sold", fontsize=9.5, color=INK_SECONDARY)
        ax.set_title(_years(sample), loc="left", fontsize=10, color=INK)
    fig.suptitle("What a position earned after it had lost one month's volatility, held at 10% volatility a year",
                 x=0.01, ha="left", fontsize=11, color=INK)
    return _save(fig, "after_loss.png")


def tools(samples: list[str]) -> Path:
    """What each tool of the bridge engineer adds to volatility when it comes to the next failure."""
    tables = {s: _read(s, "tools").dropna(subset="p_holm").set_index("tool") for s in samples}
    order = list(tables["research"].index)
    fig, ax = _axes(9, 4.4, grid="x")
    for i, sample in enumerate(samples):
        t = tables[sample].loc[order]
        y = np.arange(len(order)) + (0.17 * (2 * i - 1) if len(samples) > 1 else 0)
        ax.hlines(y, t["lo90"], t["hi90"], color=COLORS[sample], linewidth=2)
        ax.scatter(t["gain_pct"], y, s=44, color=COLORS[sample], edgecolor=SURFACE, linewidth=1.2, zorder=3,
                   label=_years(sample))
    ax.axvline(0, color=INK_SECONDARY, linewidth=0.9)
    ax.set_yticks(range(len(order)), order, color=INK)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.xaxis.set_major_formatter(lambda v, _: f"{_signed(v, 1)}%" if abs(v) > 1e-9 else "0")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    ax.set_title("What each tool adds to volatility in telling which positions break next: gain in log loss",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "tools.png")


def book_lives(sample: str) -> Path:
    """Woehler's curve of a book: volatility against the years until half of the books have reached their limit."""
    d = _read(sample, "book_lives")
    fig, ax = _axes(9, 4.4, grid="both")
    ax.plot(d["random_walk_years"], d["vol_pct"], color=INK_SECONDARY, linewidth=1.4, linestyle=(0, (5, 3)))
    names = [c for c in d if c.endswith(", years")]
    for name in names:
        long = name.startswith("long only")
        ax.plot(d[name], d["vol_pct"], color=ORANGE if long else BLUE, linewidth=2 if long else 1.4, marker="o",
                markersize=5, markeredgecolor=SURFACE, alpha=1 if long else 0.75)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["3 months", "6 months", "1 year", "2 years", "4 years", "8 years"])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.annotate("random walk", (d["random_walk_years"].iloc[0], d["vol_pct"].iloc[0]), xytext=(4, 6), ha="center",
                textcoords="offset points", fontsize=9, color=INK)
    ax.annotate("long only", (d["long only, years"].iloc[0], d["vol_pct"].iloc[0]), xytext=(-8, -3), ha="right",
                textcoords="offset points", fontsize=9, color=INK)
    ax.annotate("trend, momentum, carry", (d[names[0]].iloc[1], d["vol_pct"].iloc[1]), xytext=(-2, 12), ha="left",
                textcoords="offset points", fontsize=9, color=INK)
    ax.set_ylabel("volatility a year", fontsize=9.5, color=INK_SECONDARY)
    ax.set_xlabel(f"time until half of the books had lost {BOOK_LIMIT:.0%} from their highest value", fontsize=9.5,
                  color=INK_SECONDARY)
    ax.set_title(f"Woehler curve of a book: Sharpe ratio 0.5, returns of {_years(sample)}", loc="left", fontsize=11,
                 color=INK)
    return _save(fig, "book_lives.png")


def exits() -> Path:
    """The gain of a stop by the price at which the exit is booked."""
    d = pd.read_csv(RESULTS / "paper" / "exits.csv")
    d = d[d["stop"] == STOPS[0]].set_index(["book", "exit"])
    names, order = ["momentum", "carry", "drawn by lot"], ["at the stop", "same close", "next close"]
    fig, ax = _axes(9, 4.2)
    for k, (exit_, color) in enumerate(zip(order, (ORANGE, QUIET, BLUE), strict=True)):
        x = np.arange(len(names)) + 0.27 * (k - 1)
        y = [d.loc[(n, exit_), "gain_pp"] for n in names]
        ax.bar(x, y, width=0.25, color=color, label=f"exit {exit_}" if k == 0 else f"exit at the {exit_}")
        for a, b in zip(x, y, strict=True):
            ax.annotate(_signed(b, 1), (a, max(b, 0)), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=9, color=INK)
    published = d["published_pp"].dropna()
    ax.scatter([names.index(n) - 0.27 for n, _ in published.index], published, marker="D", s=44, facecolor=SURFACE,
               edgecolor=INK, linewidth=1.3, zorder=3, label="Fan and Zhang (2024)")
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_xticks(range(len(names)), names, fontsize=10, color=INK)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} pp".replace("-", MINUS))
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK, ncols=2, borderaxespad=0)
    ax.set_ylim(top=1.3 * d["gain_pp"].max())
    ax.set_title(f"What a trailing stop of {STOPS[0]:.0%} adds to the return of a year, 1983 to 2022, before costs",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "exits.png")


def study_figures() -> list[Path]:
    samples = _scored()
    out = [woehler(samples), miner(samples), after_loss(samples), tools(samples), book_lives(samples[-1])]
    return [*out, exits()] if (RESULTS / "paper" / "exits.csv").exists() else out
