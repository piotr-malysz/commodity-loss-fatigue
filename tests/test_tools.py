import numpy as np
import pandas as pd
import pytest
from conftest import market_panel

from lossfatigue import tools
from lossfatigue.config import TASKS


@pytest.fixture(scope="module")
def table(walk):
    return tools.specimens(walk)


def test_every_tool_speaks_for_every_specimen(table, walk):
    columns = [c for extra in (tools.TOOLS | tools.TREND).values() for c in extra] + tools.VOLATILITY
    assert table[columns].notna().all().all()
    assert set(table["side"]) == {1, -1}
    assert table["month_no"].max() + 1 <= walk.months - 2          # the last quarter has no outcome yet


def test_tools_do_not_see_the_future_but_outcomes_do(walk, table):
    month = 100
    t = walk.ends[month]
    fall = np.vstack([walk.r[:t + 1], walk.r[t + 1:] - 0.03])
    other = tools.specimens(market_panel(fall))
    known = [c for c in table if c not in TASKS]
    a, b = (x[x["month_no"] == month].reset_index(drop=True) for x in (table, other))
    pd.testing.assert_frame_equal(a[known], b[known])
    longs = b["side"] == 1
    assert b.loc[longs, "5% in a month"].all()
    assert not b.loc[~longs, "5% in a month"].any()


def test_the_regression_finds_the_slopes():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.standard_normal((20000, 2)), columns=["a", "b"])
    broke = rng.random(len(f)) < 1 / (1 + np.exp(-(0.3 + 0.8 * f["a"] - 0.5 * f["b"])))
    g = tools.logit(f, ["a", "b"], broke.to_numpy())
    assert g.slopes == pytest.approx([0.3, 0.8, -0.5], abs=0.06)


def test_a_model_survives_the_table(table, tmp_path):
    tools.models(table).to_csv(tmp_path / "m.csv", index=False)
    task, tool = next(iter(TASKS)), "natural frequency"
    read = tools.from_table(pd.read_csv(tmp_path / "m.csv"), task, tool)
    again = tools.logit(table, tools.VOLATILITY + tools.TOOLS[tool], table[task].to_numpy())
    assert np.allclose(read.chance(table), again.chance(table))


def test_a_fold_is_judged_without_its_own_years(table):
    task, flipped = "5% in a month", table.copy()
    mine = flipped["month_no"] * tools.FOLDS // (flipped["month_no"].max() + 1) == 2
    before = tools.out_of_fold(table, tools.VOLATILITY, task)
    flipped.loc[mine, task] = ~flipped.loc[mine, task]
    after = tools.out_of_fold(flipped, tools.VOLATILITY, task)
    assert np.array_equal(before[mine], after[mine])
    assert not np.array_equal(before[~mine], after[~mine])


def test_volatility_tells_which_positions_break(table):
    task = "5% in a month"
    broke = table[task].to_numpy()
    chance = tools.out_of_fold(table, tools.VOLATILITY, task)
    flat = np.full(len(table), broke.mean())
    assert tools.log_loss(chance, broke).mean() < 0.95 * tools.log_loss(flat, broke).mean()
