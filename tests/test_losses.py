import numpy as np
import pytest
from conftest import market_panel

from lossfatigue import losses, study


def steady(sessions=560):
    r = 0.01 * np.where(np.arange(sessions) % 2, 1.0, -1.0)[:, None]
    p = market_panel(r)
    p.r[p.first:, 0] = 0.0
    return p


def test_a_lost_position_is_sold_at_the_next_close():
    p = steady()
    a = p.ends[0]
    p.r[a + 5, 0], p.r[a + 6, 0], p.r[a + 9, 0] = -0.05, -0.03, -0.02
    e = losses.events(p).iloc[0]
    assert (e["side"], e["sessions"], e["seen"], e["out"]) == (1, 5, a + 5, a + 6)
    unit = losses.UNIT / (0.01 * np.sqrt(21))
    assert e["after_bp"] == pytest.approx(-0.02 * 0.95 * 0.97 * unit, rel=1e-3)     # what day 6 took is lost anyway
    assert e["cost_bp"] == pytest.approx(2 * 6e-4 * unit, rel=1e-3)


def test_nobody_gets_out_on_a_day_without_a_free_close():
    p = steady()
    a = p.ends[0]
    p.r[a + 5, 0], p.r[a + 6, 0], p.r[a + 7, 0] = -0.05, np.nan, -0.04
    assert losses.events(p).iloc[0]["out"] == a + 7
    free = losses.next_free(p.r)
    assert free[a + 5, 0] == a + 7
    assert free[-1, 0] == len(p.days)


def test_losses_go_on_only_where_markets_remember(walk, tired):
    without, with_ = (losses.events(p) for p in (walk.without_drift(), tired))
    assert abs(without["after_bp"].mean()) < 25
    assert with_["after_bp"].mean() < -40
    path = losses.paths(tired, with_)
    assert path["all"].iloc[0] == 0
    assert path["all"].iloc[-1] < path["all"].iloc[21] < 0


def test_the_average_counts_every_position_once(tired):
    e = losses.events(tired)
    r = study._mean(tired, e, e["after_bp"], -1)
    assert r["estimate"] == pytest.approx(e["after_bp"].mean())
    assert r["lo90"] < r["estimate"] < r["hi90"]
    q = losses.quickly(e)
    assert study.pace(tired, e)["estimate"] == pytest.approx(e["after_bp"][q].mean() - e["after_bp"][~q].mean())


def test_next_to_the_trend_a_loss_says_less(tired, walk):
    e = losses.events(tired)
    alone, beside = e["after_bp"].mean(), losses.beyond_trend(tired, e)["estimate"]
    assert alone < beside < -alone / 2
    quiet = losses.beyond_trend(walk, losses.events(walk))
    assert quiet["lo90"] < 0 < quiet["hi90"]
