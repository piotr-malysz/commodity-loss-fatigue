import numpy as np
import pytest
from conftest import market_panel

from lossfatigue import after, guard, losses


def test_positions_know_where_they_stood_to_the_trend(tired):
    e = losses.events(tired)
    stood = after.with_trend(tired, e)
    k = 100
    a, j = tired.ends[e["month"].iloc[k]], e["market"].iloc[k]
    moved = tired.path[a, j] - tired.path[a - 252, j]
    assert stood[k] == np.sign(moved) * e["side"].iloc[k]
    assert set(np.unique(stood)) <= {-1.0, 0.0, 1.0}


def test_against_a_lasting_trend_losses_go_on(tired):
    t = after.by_trend(tired).set_index("position")
    assert t.loc["against the trend", "after_bp"] < t.loc["with the trend", "after_bp"]
    assert t["positions"].sum() <= len(losses.events(tired))
    p = after.paths(tired)
    assert list(p.columns) == ["sessions", "all", "with the trend", "against the trend"]
    assert (p.iloc[0, 1:] == 0).all()


def test_decades_cover_the_sample_once(walk):
    t = after.by_years(walk)
    assert list(t["years"]) == ["2002-2009", "2010-2019"]
    assert t["months"].tolist() == [96, 120]


def test_the_bill_for_averaging_down_by_hand():
    p = market_panel(0.01 * np.where(np.arange(560) % 2, 1.0, -1.0)[:, None])       # a volatility of 1% a day
    p.r[p.first:, 0] = 0.0
    p.r[p.first:p.first + 3, 0] = [-0.05, -0.03, -0.04]
    # five volatilities down after the first day: 5 / 9.17 of the position is bought at the second close and loses four
    bill = after.averaging_down(p).iloc[0]
    assert bill["broken"] == 1
    assert bill["cost_bp"] == pytest.approx(1000 / np.sqrt(252) * 4 * 5 / (2 * np.sqrt(21)), rel=1e-3)


def test_averaging_down_costs_where_losses_go_on(tired):
    assert after.averaging_down(tired).iloc[0]["lo90"] > 0


def test_the_questions_wait_for_the_scoring(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("lossfatigue.prices.by_contract", lambda *a, **k: pytest.fail("read the data"))
    with pytest.raises(guard.NotScored):
        after.run()
