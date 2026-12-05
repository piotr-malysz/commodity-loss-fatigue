import json

import numpy as np
import pandas as pd
import pytest

from market_fatigue import data, survival
from market_fatigue.data import SegmentStack
from market_fatigue.theory import drawdown_depth


def _stack(*paths, start=None):
    T = max(len(p) for p in paths)
    logp = np.full((T, len(paths)), np.nan)
    for j, p in enumerate(paths):
        logp[: len(p), j] = p
    starts = np.zeros(len(paths), dtype=np.int64) if start is None else np.asarray(start)
    return SegmentStack(logp, np.arange(len(paths)), np.array([len(p) for p in paths]), starts)


def _gbm_stack(K=150, T=1500, mu=0.0004, seed=0):
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.uniform(np.log(0.008), np.log(0.04), K))
    r = mu + sig * rng.standard_normal((T - 1, K))
    logp = np.vstack([np.zeros(K), np.cumsum(r, axis=0)])
    return SegmentStack(logp, np.arange(K), np.full(K, T), np.zeros(K, dtype=np.int64)), sig


def test_ex_ante_episodes_start_after_burn_and_use_only_the_past():
    D = float(drawdown_depth(0.2))
    rng = np.random.default_rng(3)
    past = np.cumsum(0.01 * rng.standard_normal(10))
    path = np.r_[past, past[-1] + np.array([0.05, -D + 0.05 - 0.001, 0.0, 0.02])]
    path = np.r_[path, path[-1] + 0.001 * np.arange(1, 31)]
    eps = survival.extract_ex_ante(_stack(path), 0.2, window=5, min_obs=3, burn=9)
    assert list(eps.start) == [9, 11]
    assert list(eps.duration) == [2, path.size - 1 - 11]
    assert list(eps.failed) == [True, False]
    r = np.diff(path)
    assert eps.sigma_ex_ante[0] == pytest.approx(np.std(r[4:9], ddof=1))
    assert eps.sigma_ex_ante[1] == pytest.approx(np.std(r[6:11], ddof=1))


def test_quarter_pieces_reproduce_the_whole_episode_likelihood():
    p = data.synthetic_panel(25, 900, seed=4)
    seg = data.segment_panel(p, {})
    st = data.stack_segments(p, seg)
    eps = survival.extract_ex_ante(st, 0.10, window=120, min_obs=40, burn=60)
    P = survival.make_pieces(eps, st, survival.quarter_codes(p.dates))
    W = survival.whole_pieces(eps)
    assert P.ep.size > len(eps)
    assert P.event.sum() == eps.failed.sum()
    X, ok = survival.design(eps.sigma_ex_ante)
    for dist in ("lognormal", "weibull"):
        t1, n1 = survival.fit_aft(P, X, ok, dist=dist)
        t2, n2 = survival.fit_aft(W, X, ok, dist=dist)
        assert np.allclose(t1, t2, atol=1e-4)
        assert n1 == pytest.approx(n2, rel=1e-8)


def test_aft_recovers_a_censored_lognormal_law():
    rng = np.random.default_rng(7)
    n = 4000
    s = np.exp(rng.uniform(np.log(0.01), np.log(0.04), n))
    N = np.exp(1.0 - 1.6 * np.log(s) + 0.6 * rng.standard_normal(n))
    cap = np.quantile(N, 0.7)
    dur = np.ceil(np.minimum(N, cap))
    P = survival.Pieces(ep=np.arange(n), a=np.zeros(n), b=dur, event=N < cap, quarter=np.zeros(n, dtype=np.int64))
    X, ok = survival.design(s)
    th, _ = survival.fit_aft(P, X, ok)
    assert -th[1] == pytest.approx(1.6, abs=0.08)
    assert np.exp(th[2]) == pytest.approx(0.6, abs=0.05)
    keep = N < cap
    slope_naive = -np.polyfit(np.log(s[keep]), np.log(dur[keep]), 1)[0]
    assert slope_naive < -th[1] - 0.2


def test_theory_offset_is_unbiased_on_a_constant_volatility_gbm():
    mu = 0.0004
    st, _ = _gbm_stack(mu=mu)
    eps = survival.extract_ex_ante(st, 0.2, window=250, min_obs=60, burn=250)
    D = float(drawdown_depth(0.2))
    ln_med = survival.theory_log_median(mu, D)
    X, ok = survival.design(eps.sigma_ex_ante)
    s = np.where(ok, eps.sigma_ex_ante, 0.02)
    Xo = np.column_stack([np.ones(len(eps)), np.log(s / 0.0134)])
    th, _ = survival.fit_aft(survival.whole_pieces(eps), Xo, ok, ln_med(s))
    assert abs(th[0]) < 0.15 and abs(th[1]) < 0.25


def test_mu_crossing_and_block_counts():
    assert survival.mu_crossing(np.array([0.0, 0.1, 0.2]), np.array([-0.2, 0.2, 0.6])) == pytest.approx(0.05)
    assert survival.mu_crossing(np.array([0.0, 0.1]), np.array([0.3, 0.5])) == 0.0
    rng = np.random.default_rng(0)
    c = survival.mbb_counts(19, 2, rng)
    assert c.sum() == 19 and c.size == 19
    w = survival.draw_weights("both", np.array([0, 0, 1, 2]), np.array([5, 6, 6, 7]), 3, 5, 3, 1, rng)
    assert w.shape == (4,) and np.all(w >= 0) and np.all(w == np.round(w))
    assert np.all(survival.draw_weights("stock", np.array([0, 1]), np.array([0, 0]), 2, 0, 1, 1, rng) >= 0)


def test_analyze_end_to_end_on_a_synthetic_panel():
    p = data.synthetic_panel(30, 1300, seed=5)
    seg = data.segment_panel(p, {})
    res = survival.analyze(p, seg, 0.15, window=120, min_obs=40, burn=60, n_boot=6, n_null=2, log=lambda *a: None)
    assert np.isfinite(res.m) and np.isfinite(res.v1_m)
    assert set(res.boot) == set(survival.SCHEMES)
    txt = survival.format_report(res)
    assert "stocks × quarters" in txt and "Kaplan–Meier" in txt
    json.dumps(survival.to_json(res), default=float)
    assert isinstance(res.km_table, pd.DataFrame) and len(res.km_table) >= 5
