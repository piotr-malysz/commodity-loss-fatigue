import numpy as np
import pandas as pd
import pytest

from market_fatigue import data, robustness, forecast, search
from market_fatigue.forecast import Backtest


@pytest.fixture(scope="module")
def small():
    p = data.synthetic_panel(20, 1400, seed=12, spread_median=1e-5)
    seg = data.segment_panel(p, {})
    return p, seg, forecast.build_features(p, seg)


def test_yang_zhang_matches_close_to_close(small):
    p, seg, f = small
    day = search.pairs_full(seg.pair_mask(p.shape))
    yz = robustness.yang_zhang(p, day, 60)
    m = np.isfinite(yz) & np.isfinite(f.sigma60)
    assert np.median(yz[m] / f.sigma60[m]) == pytest.approx(1.0, abs=0.15)


def test_garch_is_causal_and_positive(small):
    p, seg, f = small
    g = robustness.garch_forecast(f.r, 21, refit=252, start=400)
    t0 = 1000
    r2 = f.r.copy()
    r2[t0 + 1 :] *= 3.0
    g2 = robustness.garch_forecast(r2, 21, refit=252, start=400)
    assert np.allclose(g[: t0 + 1], g2[: t0 + 1], equal_nan=True)
    assert np.nanmin(g) > 0 and np.isfinite(g[600:]).mean() > 0.95


def test_garch_tracks_volatility(small):
    p, seg, f = small
    g = robustness.garch_forecast(f.r, 21)
    fut = np.sqrt(forecast.forward_mean(f.r * f.r, 21))
    m = np.isfinite(g) & np.isfinite(fut) & np.isfinite(f.sigma60)
    c_g = np.corrcoef(np.log(g[m]), np.log(fut[m] + 1e-9))[0, 1]
    assert c_g > 0.3


def _clustered_backtest(n_days=300, n_stocks=80, seed=0):
    rng = np.random.default_rng(seed)
    origin = np.repeat(np.arange(n_days) * 5, n_stocks)
    dates = pd.bdate_range("2010-01-01", periods=n_days * 5)[origin]
    y = (rng.random(origin.size) < 0.3).astype(float)
    shock = np.repeat(rng.normal(0, 0.05, n_days), n_stocks)
    base = np.full(origin.size, 0.3)
    model = np.clip(base + np.where(y == 1, shock, -shock), 0.01, 0.99)
    return Backtest(L=0.1, H=21, dates=dates, y=y, p={"climatology": base, "logit σ": base, "M": model},
                    origin=origin, step=5)


def test_bootstrap_is_clustered_by_date():
    bt = _clustered_backtest()
    lo_n, hi_n = robustness.naive_iid_ci(bt, "M", "logit σ")
    c = bt.compare("M", "logit σ")
    assert (c["ci95"][1] - c["ci95"][0]) > 3 * (hi_n - lo_n)


def test_robustness_report_fields():
    bt = _clustered_backtest()
    r = robustness.robustness(bt, "M")
    assert r["n_days"] == 300 and r["positive_years"][1] >= 5
    assert {"excl. 2008–2009", "excl. 2020", "ci_block ~1 year"} <= set(r)
