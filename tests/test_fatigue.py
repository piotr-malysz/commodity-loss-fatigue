from collections import Counter

import numpy as np
import pandas as pd
import pytest
from conftest import market_panel, restless

from lossfatigue import fatigue
from lossfatigue.config import BY_CONTRACT


def test_damage_loss_and_the_cost_of_adding_add_up(tired):
    """Miner's rule as an identity: squared loss = damage + cost of holding more in proportion to the loss."""
    d = fatigue.miner(tired, 2.0)
    assert np.allclose(d.squares, d.damage + d.adding)
    assert d.opened == len(d.broken) + 2 * len(tired.markets)       # one position a side is open at the end


def test_damage_by_hand():
    r = np.zeros((560, 1))
    r[:, 0] = np.where(np.arange(560) % 2, 0.01, -0.01)             # a volatility of one per cent, forever
    p = market_panel(r)
    p.r[p.first:, 0] = 0.0
    p.r[p.first:p.first + 4, 0] = [0.01, -0.02, 0.03, -0.05]
    d = fatigue.miner(p, 1.0)
    # long: +1 is a new best (0), -2 (4), +3 repairs 2 of it: 9 - 1, -5 (25) breaks it at sqrt(21) = 4.58
    assert d.damage[:, 0].sum() == pytest.approx(0 + 4 + 8 + 25)
    assert d.squares[:, 0].sum() == pytest.approx(25)
    assert d.broken.query("side == 1").iloc[0]["life"] == 4


def test_without_memory_the_damage_adds_up_to_one(walk):
    rng = np.random.default_rng(1)
    sums = [fatigue.miner(walk.scrambled(rng), 2.0).total for _ in range(12)]
    assert np.mean(sums) == pytest.approx(1.0, abs=0.02)


def test_losses_that_feed_on_themselves_break_positions_early(tired):
    assert fatigue.miner(tired, 2.0).total < 0.9


def test_losses_that_heal_let_positions_take_more():
    p = market_panel(restless(3000, 8, np.random.default_rng(2), memory=-0.15))
    assert fatigue.miner(p, 2.0).total > 1.1


def test_who_adds_a_day_later_pays_for_the_next_day(tired):
    now, later = fatigue.miner(tired, 1.0), fatigue.miner(tired, 1.0, delay=1)
    assert np.allclose(now.squares, later.squares)
    assert 0 < later.adding.sum() < now.adding.sum() * 1.3


def test_lives_run_from_the_opening_to_the_loss():
    r = np.zeros((900, 1))
    r[:, 0] = 0.01 * np.where(np.arange(900) % 2, 1, -1)
    p = market_panel(r)
    a = p.ends[0]
    p.r[a + 1:, 0] = 0.0
    p.r[a + 3, 0], p.r[a + 10, 0] = 0.02, -0.08
    e = fatigue.lives(p, limits=(0.05,)).query("month == 0").set_index("side")
    assert (e.loc[1, "life"], e.loc[1, "broke"]) == (10, True)
    assert (e.loc[-1, "life"], e.loc[-1, "broke"]) == (252, False)
    assert e.loc[1, "stress"] == pytest.approx(0.01 / -np.log(0.95), rel=0.01)


def test_the_fit_recovers_a_curve_with_run_outs():
    rng = np.random.default_rng(7)
    x = np.exp(rng.uniform(np.log(0.04), np.log(0.4), 6000))
    life = np.exp(1.0 - 1.6 * np.log(x) + 0.7 * rng.standard_normal(len(x)))
    e = pd.DataFrame({"stress": x, "life": np.ceil(np.minimum(life, 100)), "broke": life < 100})
    c = fatigue.fit(e)
    assert (c.a, c.m, c.scatter) == pytest.approx((1.0, 1.6, 0.7), abs=0.1)
    broke = e[e["broke"]]
    assert -np.polyfit(np.log(broke["stress"]), np.log(broke["life"]), 1)[0] < c.m - 0.1        # run-outs matter


def test_life_and_chance_are_two_sides_of_the_curve():
    c = fatigue.Curve(1.0, 1.6, 0.9)
    assert c.chance(c.life(0.2, 0.3), 0.2) == pytest.approx(0.3)


def test_rainflow_reproduces_the_example_of_astm_e1049():
    count = Counter()
    for size, n in fatigue.count_cycles([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        count[size] += n
    assert dict(count) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_turning_points_are_known_one_session_later():
    points, known = fatigue.turning_points(np.array([0.0, 1.0, 2.0, 1.0, 1.0, 3.0, 2.0]))
    assert list(points) == [0.0, 2.0, 1.0, 3.0]
    assert list(known) == [0, 3, 5, 6]


def test_the_equivalent_range_of_equal_cycles_is_their_range():
    steps = np.tile([0.01] * 5 + [-0.01] * 5, 80)
    p = market_panel(np.expm1(steps)[:, None])
    c = fatigue.cycles(p)
    per_session = 1 / 10
    assert c["range3"][-1, 0] == pytest.approx(np.log(0.05 * per_session ** (1 / 3)), abs=0.02)
    assert c["range5"][-1, 0] == pytest.approx(np.log(0.05 * per_session ** (1 / 5)), abs=0.02)


def test_cycles_do_not_see_the_future(walk):
    t = 3000
    before = fatigue.cycles(walk)
    changed = market_panel(np.vstack([walk.r[:t + 1], -2 * walk.r[t + 1:]]))
    after = fatigue.cycles(changed)
    assert all(np.allclose(before[k][:t + 1], after[k][:t + 1], equal_nan=True) for k in before)


def test_a_failure_repairs_the_damage():
    path = np.r_[np.linspace(0, 0.3, 300), np.linspace(0.3, -0.1, 300)][:, None]
    damage, age = fatigue.repaired_damage(path, 0.2)
    broke = np.flatnonzero(np.maximum.accumulate(path[:, 0]) - path[:, 0] >= -np.log(0.8))[0]
    assert age[broke, 0] == broke + 1
    assert age[broke + 1, 0] == 1
    assert damage[broke + 1, 0] < 0.01 * damage[broke, 0]


def test_the_names_of_the_markets_are_known(walk):
    assert walk.markets == BY_CONTRACT[:12]
