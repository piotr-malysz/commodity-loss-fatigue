import numpy as np
import pandas as pd
import pytest

from market_fatigue import data


@pytest.fixture(scope="module")
def panel():
    return data.synthetic_panel(25, 600, seed=11)


def test_csv_roundtrip(tmp_path, panel):
    rows = []
    for k, t in enumerate(panel.tickers):
        for i, d in enumerate(panel.dates):
            rows.append((d.date(), panel.open[i, k], panel.high[i, k], panel.low[i, k], panel.close[i, k], 1000, t))
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "Name"])
    df = df.drop(index=5)
    f = tmp_path / "all_stocks_5yr.csv"
    df.to_csv(f, index=False)
    p = data.load_csv(f)
    assert p.shape == panel.shape
    assert np.isnan(p.close).sum() == 1
    assert np.allclose(np.nan_to_num(p.close), np.nan_to_num(np.where(np.isnan(p.close), 0, panel.close)))


def test_segmentation_cuts_bad_print_and_event(panel):
    bad, events = data.inject_artifacts(panel, seed=1)
    seg = data.segment_panel(bad, events, min_length=20)
    assert len(seg.bad_prints) == 1 and len(seg.event_cuts) == 1
    name, when = seg.event_cuts[0]
    k = int(np.flatnonzero(bad.tickers == name)[0])
    t = int(bad.dates.get_loc(when))
    assert all(not (s.start < t < s.stop) for s in seg.segments if s.ticker == k)
    assert seg.pair_mask(bad.shape)[t - 1, k] == False


def test_market_crash_with_rebound_is_not_a_bad_print(panel):
    f = {n: getattr(panel, n).copy() for n in data.FIELDS}
    t = 300
    for n in data.FIELDS:
        f[n][t:] *= 0.8
        f[n][t + 1 :] *= 1.18
    crash = data.Panel(panel.dates, panel.tickers, **f)
    assert data.segment_panel(crash, {}, min_length=20).bad_prints == []


def test_invalid_candles_are_masked():
    p = data.synthetic_panel(3, 50, seed=0)
    h = p.high.copy()
    h[10, 0] = p.low[10, 0] * 0.5
    q = data._sanitize(data.Panel(p.dates, p.tickers, p.open, h, p.low, p.close))
    assert np.isnan(q.high[10, 0]) and np.isfinite(q.close[10, 0])
