from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from zmeczenie import ekonomia
from zmeczenie.ekonomia import HOLD_ALL
from zmeczenie.prognoza import Backtest


def _toy(T=1500, K=40, step=5, seed=0):
    rng = np.random.default_rng(seed)
    vol = np.where(rng.random((T, K)) < 0.003, 0.04, 0.01)
    vol = pd.DataFrame(vol).rolling(30, min_periods=1).max().to_numpy()
    r = rng.normal(0.0003, vol)
    origins = np.arange(100, T - 21, step)
    y = (vol[origins] > 0.02).astype(float)
    oo, kk = np.meshgrid(origins, np.arange(K), indexing="ij")
    keep = rng.random(oo.shape) < 0.95
    yv = y[keep]
    p = {"klimatologia": np.full(yv.size, yv.mean()),
         "wróżka": np.clip(0.1 + 0.8 * yv, 0, 1),
         "szum": rng.random(yv.size)}
    bt = Backtest(L=0.1, H=21, dates=pd.bdate_range("2000-01-03", periods=T)[oo[keep]], y=yv, p=p,
                  origin=oo[keep], step=step, stock=kk[keep])
    f = SimpleNamespace(r=r, dates=pd.bdate_range("2000-01-03", periods=T))
    return bt, f


def test_cut_rule_excludes_highest_p():
    bt, f = _toy()
    g = ekonomia.to_grid(bt, f.r.shape[1])
    held = ekonomia.held_mask(g, "wróżka", "cut", 0.2)
    n_u = g.universe.sum(axis=1)
    assert np.array_equal(n_u - held.sum(axis=1), np.rint(0.2 * n_u).astype(int))
    p = g.p["wróżka"]
    j = 30
    ex = g.universe[j] & ~held[j]
    assert p[j][ex].min() >= p[j][held[j]].max()


def test_time_rule_uses_only_the_past():
    bt, f = _toy()
    g = ekonomia.to_grid(bt, f.r.shape[1])
    h1 = ekonomia.held_mask(g, "szum", "time", 0.8)
    j0 = 60
    g.p["szum"][j0 + 1:] = np.where(g.universe[j0 + 1:], 0.999, np.nan)
    h2 = ekonomia.held_mask(g, "szum", "time", 0.8)
    assert np.array_equal(h1[: j0 + 1], h2[: j0 + 1])
    assert 0.7 < h1[100:].sum() / g.universe[100:].sum() < 0.9


def test_portfolio_returns_and_costs():
    bt, f = _toy()
    g = ekonomia.to_grid(bt, f.r.shape[1])
    R = np.expm1(f.r)
    pf = ekonomia.portfolio(g, g.universe, R, bt.step, cost=0.0)
    j = 10
    days = np.arange(g.origins[j] + 1, g.origins[j] + bt.step + 1)
    w = g.universe[j] / g.universe[j].sum()
    expect = (np.nan_to_num(R[days]) * w).sum(axis=1)
    assert np.allclose(pf.gross[pf.day_j == j], expect)
    assert np.allclose(pf.exposure, 1.0)
    pf_c = ekonomia.portfolio(g, g.universe, R, bt.step, cost=0.001)
    assert np.isclose((pf.gross - pf_c.net).sum(), 0.001 * pf.traded.sum())


def test_evaluate_rules_makes_sense():
    bt, f = _toy()
    res = ekonomia.evaluate_rules(bt, f, models=("wróżka", "szum"))
    t = res.table
    assert t.loc[("odcięcie 20%", HOLD_ALL), "ekspozycja"] == pytest.approx(1.0)
    assert t.loc[("odcięcie 20%", "wróżka"), "ekspozycja"] == pytest.approx(0.8, abs=0.01)
    assert t.loc[("odcięcie 20%", "wróżka"), "lift"] > 2.0
    assert t.loc[("odcięcie 20%", "szum"), "lift"] == pytest.approx(1.0, abs=0.15)
    assert t.loc[("odcięcie 20%", "wróżka"), "zmiennosc"] < t.loc[("odcięcie 20%", "szum"), "zmiennosc"]
    c = res.compare("odcięcie 20%", "wróżka", "szum")
    assert c["ci_avoided"][0] > 0


def test_sharpe_diff_ci_covers_zero_for_identical_noise():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0004, 0.01, 3000)
    b = a + rng.normal(0, 0.001, 3000)
    d, (lo, hi) = ekonomia.sharpe_diff(a, b)
    assert lo < d < hi and lo < 0 < hi


def test_breakeven_cost():
    assert ekonomia._breakeven(-0.01, 0.5) == 0.0
    assert np.isinf(ekonomia._breakeven(0.01, -0.1))
    assert ekonomia._breakeven(0.01, 1.0) == pytest.approx(0.005)
