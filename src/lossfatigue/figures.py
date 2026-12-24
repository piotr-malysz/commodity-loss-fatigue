"""The figures of the study, from the tables in results/."""
from pathlib import Path

import numpy as np
import pandas as pd

from .books import endurance
from .config import BOOK_LIMIT, FIGURES, LIMITS, MAIN_DEPTH, RESULTS, RUN_OUT, SAMPLES, STOPS
from .fatigue import Curve
from .theory import MEDIAN, effective_depth, expected_life

INK, INK_SECONDARY, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, QUIET = "#2a78d6", "#eb6834", "#a3a19a"
DPI = 160
STYLE = {"font.family": "DejaVu Sans", "text.hinting": "default", "figure.dpi": 100}      # the same on every machine
COLORS = {"research": BLUE, "holdout": ORANGE, "later": ORANGE}       # orange: years that were scored once
MINUS = "\N{MINUS SIGN}"
FIVE_YEARS = 120                # positions of a market, long and short; milk had fewer before 2001


def _axes(width: float, height: float, columns: int = 1, grid: str = "y", **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(STYLE)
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


def _years(sample: str) -> str:
    s = SAMPLES[sample]
    return f"{s.start[:4]} to {s.end[:4]}"


def _read(sample: str, name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / sample / f"{name}.csv")


def _signed(v: float, digits: int = 0) -> str:
    return f"{v:+.{digits}f}".replace("-", MINUS)


def woehler() -> Path:
    """The S-N curve: stress against the life of the median position, one dot for a market and a limit."""
    fig, ax = _axes(9, 5.4, grid="both")
    c = _read("research", "curve").iloc[0]
    curve = Curve(c["a"], c["m"], c["scatter"])
    s = np.geomspace(0.035, 1.0, 200)
    ax.fill_betweenx(s, curve.life(s, 0.25), curve.life(s, 0.75), color=QUIET, alpha=0.18, linewidth=0)
    ax.plot(curve.life(s), s, color=INK, linewidth=2)
    walk = MEDIAN * expected_life(s, effective_depth(1.0, s))
    ax.plot(walk, s, color=INK_SECONDARY, linewidth=1.4, linestyle=(0, (5, 3)))
    for sample in ("holdout", "research"):
        d = _read(sample, "markets").query(f"positions >= {FIVE_YEARS}")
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
    ax.set_title(f"Wöhler curve of commodity positions: every market with loss limits of {limits}", loc="left",
                 fontsize=11, color=INK)
    return _save(fig, "woehler.png")


def miner() -> Path:
    """Miner's sum at failure in every sample and in every decade."""
    rows = []
    for sample, name in (("holdout", "holdout"), ("research", "research sample")):
        r = _read(sample, "miner").set_index("depth").loc[MAIN_DEPTH]
        rows.append((f"{name},\n{_years(sample)}", r["sum"], r["lo90"], r["hi90"], COLORS[sample], 74))
    decades = _read("after", "by_years").query("source == 'by contract'")
    rows += [None, *((r["years"].replace("-", " to "), r["sum"], r["sum_lo90"], r["sum_hi90"], COLORS[r["sample"]], 34)
                     for _, r in decades.iterrows())]
    chance = 1.645 * _read("holdout", "miner").set_index("depth").loc[MAIN_DEPTH, "chance_sd"]
    fig, ax = _axes(9, 4.7, grid="x")
    ax.fill_between([1 - chance, 1 + chance], -0.6, len(rows) - 0.5, color=QUIET, alpha=0.18, linewidth=0)
    ax.plot([1, 1], [-0.6, len(rows) - 0.5], color=INK_SECONDARY, linewidth=0.9)
    for k, row in enumerate(rows):
        if row:
            _, value, low, high, color, size = row
            ax.plot([low, high], [k, k], color=color, linewidth=2, solid_capstyle="round")
            ax.scatter(value, k, s=size, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.annotate(f"{value:.2f}", (value, k), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=9, color=INK)
    ax.set_yticks([k for k, row in enumerate(rows) if row], [row[0] for row in rows if row], color=INK)
    ax.set_ylim(len(rows) - 0.5, -1.3)
    ax.set_xlim(0.79, 1.04)
    ax.text(1, -0.95, "no memory", ha="center", va="center", fontsize=9, color=INK_SECONDARY)
    ax.annotate("losses feed on themselves", (0.795, -0.95), xytext=(0.90, -0.95), va="center", ha="center", fontsize=9,
                color=INK_SECONDARY, arrowprops={"arrowstyle": "->", "color": QUIET})
    ax.set_title(f"Miner's sum of positions that broke at {MAIN_DEPTH:g} monthly volatilities, with 90% intervals",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "miner.png")


def after_loss() -> Path:
    """What positions earned after they had lost a month's volatility, with and against the trend of the past year."""
    samples = ("holdout", "research", "later")
    paths = _read("after", "paths").query("source == 'by contract'")
    fig, axes = _axes(10, 4.1, len(samples), sharey=True)
    for ax, sample in zip(axes, samples, strict=True):
        d = paths[paths["sample"] == sample]
        for name, color in (("with the trend", QUIET), ("against the trend", COLORS[sample])):
            ax.plot(d["sessions"], d[name], color=color, linewidth=2.2, solid_joinstyle="round",
                    label=f"{name}: {_signed(d[name].iloc[-1])} bp")
        ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK, borderaxespad=0.1, handlelength=1.4)
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        ax.set_xticks([0, 21, 42, 63])
        ax.set_xlim(0, 63)
        ax.set_ylim(-190, 48)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} bp".replace("-", MINUS))
        ax.set_title(_years(sample), loc="left", fontsize=10, color=INK)
    axes[1].set_xlabel("sessions after the close at which it could be sold", fontsize=9.5, color=INK_SECONDARY)
    fig.suptitle("What a position earned after it had lost one month's volatility, by where it stood to the trend of "
                 "the past year", x=0.01, ha="left", fontsize=11, color=INK)
    return _save(fig, "after_loss.png")


def tools() -> Path:
    """What each tool of the bridge engineer adds to volatility when it comes to the next failure."""
    tables = {s: _read(s, "tools").dropna(subset="p_holm").set_index("tool") for s in ("holdout", "research")}
    order = list(tables["holdout"].sort_values("gain_pct", ascending=False).index)
    fig, ax = _axes(9, 4.4, grid="x")
    for i, (sample, t) in enumerate(tables.items()):
        y = np.arange(len(order)) + 0.17 * (2 * i - 1)
        ax.hlines(y, t.loc[order, "lo90"], t.loc[order, "hi90"], color=COLORS[sample], linewidth=2)
        ax.scatter(t.loc[order, "gain_pct"], y, s=44, color=COLORS[sample], edgecolor=SURFACE, linewidth=1.2, zorder=3,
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
    """Wöhler's curve of a book: volatility against the years until half of the books have reached their limit."""
    d, limit = _read(sample, "book_lives"), 100 * endurance(BOOK_LIMIT)
    fig, ax = _axes(9, 4.6, grid="both")
    ax.axhline(limit, color=INK_SECONDARY, linewidth=1, linestyle=(0, (1, 2)))
    ax.text(0.235, limit + 0.25, f"endurance limit {limit:.1f}%", fontsize=9, color=INK_SECONDARY)
    ax.plot(d["random walk"], d["vol_pct"], color=INK_SECONDARY, linewidth=1.4, linestyle=(0, (5, 3)))
    for name in [c for c in d if c not in ("vol_pct", "random walk")]:
        long = name == "long only"
        ax.plot(d[name], d["vol_pct"], color=INK if long else QUIET, linewidth=2 if long else 1.6, marker="o",
                markersize=5.5, markeredgecolor=SURFACE, zorder=3 if long else 2)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["3 months", "6 months", "1 year", "2 years", "4 years", "8 years"])
    ax.minorticks_off()
    ax.set_xlim(0.23, 9.5)
    ax.set_ylim(3.6, 20.8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    for name, column, row, offset, side in (("random walk", "random walk", 0, (0, 10), "center"),
                                            ("trend, momentum, carry", "momentum", 0, (0, -15), "center"),
                                            ("long only", "long only", 1, (-9, -7), "right")):
        ax.annotate(name, (d[column].iloc[row], d["vol_pct"].iloc[row]), xytext=offset, textcoords="offset points",
                    ha=side, fontsize=9, color=INK)
    ax.set_ylabel("volatility a year", fontsize=9.5, color=INK_SECONDARY)
    ax.set_xlabel(f"time until half of the books had lost {BOOK_LIMIT:.0%} from their highest value", fontsize=9.5,
                  color=INK_SECONDARY)
    ax.set_title(f"Wöhler curve of a book: Sharpe ratio 0.5, returns of {_years(sample)}", loc="left", fontsize=11,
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
        for a, b in zip(x, y, strict=True):         # the first number inside its bar, clear of the published one
            ax.annotate(_signed(b, 1), (a, max(b, 0)), xytext=(0, 3 if k else -14), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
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
    """All figures; the tables of every sample have to be there."""
    return [woehler(), miner(), after_loss(), exits(), tools(), book_lives("holdout")]
