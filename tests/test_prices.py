import numpy as np
import pandas as pd
import pytest
from conftest import market_panel

from lossfatigue import data, prices
from lossfatigue.config import Sample


def rows(stamps, price, held=20101200, ahead=20110300, forward=None):
    n = len(stamps)
    return pd.DataFrame({"DATETIME": pd.to_datetime(stamps), "PRICE": price, "FORWARD": forward or [np.nan] * n,
                         "PRICE_CONTRACT": held, "FORWARD_CONTRACT": ahead})


def test_an_afternoon_price_beats_the_row_of_the_night():
    d = prices.daily(rows(["2005-03-01 23:00", "2012-03-01 11:00", "2012-03-01 19:00", "2012-03-01 23:00",
                           "2012-03-02 10:00", "2012-03-02 23:00", "2012-03-03 23:00"], [1, 2, 3, 4, 5, 6, 7]))
    assert list(d["PRICE"]) == [1, 3, 6]            # the only row; the last of the afternoon; no afternoon; no Saturday


def test_a_roll_earns_the_return_of_the_new_contract():
    d = rows(["2005-01-03", "2005-01-04", "2005-01-05"], [100.0, 121.0, 110.0], [1, 2, 2], [2, 3, 3], [110.0, 0, 0])
    r = prices.across_rolls(d)
    assert np.isnan(r.iloc[0])
    assert list(r.iloc[1:]) == pytest.approx([0.10, 110 / 121 - 1])


def test_a_limit_is_a_largest_move_that_comes_back_to_the_tick():
    rng = np.random.default_rng(0)
    move = np.clip(rng.normal(0, 1.0, 400).round(2), -2.9, 2.9)
    move[[50, 51, 90, 120, 300]] = [3.0, 3.0, -3.0, 3.0, 3.0]
    price = pd.Series(300 + np.cumsum(move), pd.bdate_range("1990-01-01", periods=400))
    held = pd.Series(1, price.index)
    assert list(np.flatnonzero(prices.limit_days(price, held))) == [50, 51, 90, 120]        # around 300 there is one
    price = pd.Series(300 + np.cumsum(rng.normal(0, 1, 400)), price.index)
    assert not prices.limit_days(price, held).any()


def test_a_locked_day_is_paid_at_the_next_free_close():
    r = pd.Series([0.01, 0.03, 0.03, -0.02, 0.0])
    out = prices.skip_limits(r, pd.Series([False, True, True, False, False]))
    assert out.isna().tolist() == [False, True, True, False, False]
    assert out.iloc[3] == pytest.approx(1.03 * 1.03 * 0.98 - 1)
    assert (1 + out).prod() == pytest.approx((1 + r).prod())


def test_carry_is_positive_when_the_nearer_contract_is_dearer():
    n = 30
    near = pd.DataFrame({"PRICE": [100.0] * n, "PRICE_CONTRACT": 20100600, "CARRY": 102.0, "CARRY_CONTRACT": 20100300})
    far = near.assign(CARRY=98.0, CARRY_CONTRACT=20100900)
    assert prices.carry(near).iloc[-1] == pytest.approx(0.08)
    assert prices.carry(far).iloc[-1] == pytest.approx(0.08)


def test_a_market_that_hardly_moves_is_left_out():
    r = 0.01 * np.random.default_rng(0).standard_normal((700, 3))
    r[:, 1] = np.where(np.arange(700) % 3 == 0, 0.0, r[:, 1])
    r[600:, 2] = np.nan
    p = market_panel(r)
    assert p.live[p.ends[0]].tolist() == [True, False, True]
    assert p.live[-1].tolist() == [True, False, False]


def test_months_run_from_one_opening_to_the_next(walk):
    assert walk.days[walk.first] == pd.Timestamp("2002-01-01")
    assert walk.ends[0] == walk.first - 1
    assert list(walk.month_of(walk.ends[:3] + 1)) == [0, 1, 2]
    assert walk.month_of(walk.ends[1]) == 0
    with pytest.raises(ValueError):
        market_panel(walk.r, first="2002-01-15")


def test_the_age_of_a_market_counts_from_its_first_price():
    r = 0.01 * np.random.default_rng(0).standard_normal((700, 2))
    r[:300, 1] = np.nan
    age = market_panel(r).age
    assert (age[0, 0], age[299, 1], age[300, 1], age[-1, 1]) == (0, -1, 0, 399)


def test_random_signs_keep_the_size_of_every_day(walk):
    s = walk.scrambled(np.random.default_rng(0))
    assert np.allclose(np.abs(s.r), np.abs(walk.without_drift().r))
    assert abs(np.corrcoef(s.r[1:, 0], s.r[:-1, 0])[0, 1]) < 0.05


def test_a_run_reads_nothing_beyond_its_sample(tmp_path, monkeypatch):
    stamps = pd.bdate_range("1999-01-01", "2004-12-31") + pd.Timedelta(hours=23)
    d = rows(stamps, 100 + np.arange(len(stamps)) * 0.1)
    d.to_csv(tmp_path / "x.csv", index=False)
    monkeypatch.setattr(data, "contract_file", lambda market, folder: tmp_path / "x.csv")
    s = Sample("2001-01-01", "2002-06-28", "2000-01-01")
    got = data.contracts("CL", s.run_up, s.end)
    assert got["DATETIME"].min() == pd.Timestamp("2000-01-03 23:00")
    assert got["DATETIME"].max() == pd.Timestamp("2002-06-28 23:00")


def test_the_front_contract_jumps_after_its_last_day(monkeypatch):
    days = pd.bdate_range("2018-01-01", "2019-12-31")
    level = 100 + np.sin(np.arange(len(days)) * 0.7)
    close = pd.Series(level + 10 * (days > "2019-05-21"), days)     # the June contract of crude oil ends on 21 May
    monkeypatch.setattr(data, "front", lambda market, start, end, folder: close.loc[start:end])
    monkeypatch.setattr(prices, "AT_YAHOO", ["CL"])
    p = prices.at_yahoo(Sample("2019-01-01", "2019-12-31", "2018-01-01"))
    t = p.days.get_loc(pd.Timestamp("2019-05-22"))
    assert np.isnan(p.r[t, 0])
    assert np.nanmax(np.abs(p.r)) < 0.02
