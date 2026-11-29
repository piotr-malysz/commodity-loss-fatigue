import numpy as np
import pandas as pd

from market_fatigue import membership


def _members(tmp_path):
    p = tmp_path / "members.csv"
    pd.DataFrame({"date": ["2010-01-04", "2012-06-01"], "tickers": ["AAA,BBB", "BBB,CCC,BRK.B"]}).to_csv(p, index=False)
    return p


def test_mask_follows_latest_composition(tmp_path):
    m = membership.load_membership(_members(tmp_path))
    dates = pd.DatetimeIndex(["2009-12-31", "2010-01-04", "2012-05-31", "2012-06-01", "2020-01-02"])
    mask = membership.membership_mask(dates, ["AAA", "BBB", "CCC", "BRK-B"], m)
    expected = np.array([
        [0, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 1, 1, 1],
        [0, 1, 1, 1],
    ], bool)
    np.testing.assert_array_equal(mask, expected)


def test_filter_csv_drops_non_member_days(tmp_path):
    prices = tmp_path / "prices.csv"
    rows = [(d, t, 10.0, 11.0, 9.0, 10.5) for d in ("2011-03-01", "2013-03-01") for t in ("AAA", "CCC", "ZZZ")]
    pd.DataFrame(rows, columns=["date", "Name", "open", "high", "low", "close"]).to_csv(prices, index=False)
    out = tmp_path / "pit.csv"
    info = membership.filter_csv(prices, _members(tmp_path), out)
    kept = pd.read_csv(out)
    assert set(zip(kept.date, kept.Name)) == {("2011-03-01", "AAA"), ("2013-03-01", "CCC")}
    assert info["stocks_never_member"] == 1
