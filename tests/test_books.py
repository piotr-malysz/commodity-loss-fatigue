import numpy as np
import pandas as pd
import pytest
from conftest import market_panel, restless

from lossfatigue import books


def test_halves_split_the_markets_that_are_there():
    ok = np.array([True, True, True, True, False])
    assert list(books.halves(np.array([4.0, 1.0, 3.0, 2.0, 9.0]), ok)) == [1, -1, 1, -1, 0]


def test_a_new_market_waits_for_a_year_of_prices():
    r = 0.01 * np.random.default_rng(0).standard_normal((900, 10))
    r[:400, 0] = np.nan
    p = market_panel(r)
    moved = books.year_move(p)
    held = [books.sides(p, a, moved)["long only"][0] for a in p.ends]
    assert held == [float(a >= 400 + 252) for a in p.ends]


def test_books_run_at_their_volatility(walk):
    r = books.daily(walk)
    assert list(r) == list(books.BOOKS)
    assert (r.dropna().std() * np.sqrt(252)).between(0.095, 0.107).all()


def test_books_do_not_see_the_future(walk):
    t = 3000
    changed = market_panel(np.vstack([walk.r[:t + 1], -3 * walk.r[t + 1:]]), carry=walk.carry)
    a, b = books.daily(walk), books.daily(changed)
    assert np.allclose(a.loc[:walk.days[t]], b.loc[:walk.days[t]], equal_nan=True)


def test_the_formula_is_right_for_a_book_without_memory():
    r = np.random.default_rng(1).standard_normal(6000) * 0.006
    for vol in (0.05, 0.08, 0.12):
        assert books.reached(books.years(r, vol), 0.10) == pytest.approx(books.planned(vol, 0.10), abs=0.015)


def test_a_book_is_sized_for_its_chance():
    vol = books.size(0.10)
    assert books.planned(vol, 0.10) == pytest.approx(0.05, abs=1e-4)
    assert books.size(0.10, allowed=0.8) < vol
    assert books.size(0.05) < vol < books.size(0.10, sharpe=1.0)


def test_memory_brings_the_limit_nearer():
    r = restless(20000, 1, np.random.default_rng(0), memory=0.12)[:, 0]
    vol = books.size(0.10)
    assert books.reached(books.years(r, vol), 0.10) > 1.3 * books.reached(books.years(r, vol, block=1), 0.10)


def test_the_first_day_counts_as_a_high():
    assert books.reached(np.array([[-0.06, -0.05], [0.0, -0.05]]), 0.10) == 0.5


def test_the_endurance_limit_of_a_book():
    assert books.endurance(0.10) == pytest.approx(0.0953, abs=1e-4)
    assert books.endurance(0.10, sharpe=1.0) == pytest.approx(2 * books.endurance(0.10))


def test_a_calmer_book_lives_longer():
    r = np.random.default_rng(1).standard_normal((3000, 1)) * 0.006
    t = books.lives(pd.DataFrame(r, columns=["trend"]), count=300)
    assert t["trend"].dropna().is_monotonic_decreasing
    known = t.dropna()
    assert np.allclose(known["trend"], known["random walk"], rtol=0.25)


def test_policies_share_one_chance():
    r = np.random.default_rng(2).standard_normal(3000) * 0.006
    t = books.policies(r).set_index("policy")
    assert t["chance_pct"].between(4.5, 5.0).all()
    assert t["vol_pct"].is_monotonic_increasing
