import dataclasses

import numpy as np
import pytest

from market_fatigue import data, wohler
from market_fatigue.data import SegmentStack


def _stack(*paths):
    T = max(len(p) for p in paths)
    logp = np.full((T, len(paths)), np.nan)
    for j, p in enumerate(paths):
        logp[: len(p), j] = p
    return SegmentStack(logp, np.arange(len(paths)), np.array([len(p) for p in paths]))


def test_episode_renewal_and_censoring():
    D = -np.log(0.8)
    p = np.array([0.0, 0.1, 0.0, 0.1 - D - 0.01, 0.0, 0.05])
    eps = wohler.extract_episodes(_stack(p), 0.2, ex_ante_window=2)
    assert list(eps.duration) == [3, 2]
    assert list(eps.failed) == [True, False]
    r = np.diff(p)
    assert eps.sigma[0] == pytest.approx(np.std(r[:3], ddof=1))
    assert eps.sigma_ex_ante[1] == pytest.approx(np.std(r[1:3], ddof=1))
    assert np.isnan(eps.sigma_ex_ante[0])


def test_ragged_segments():
    D = -np.log(0.9)
    a = np.array([0.0, -D - 0.001, 0.0])
    b = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    eps = wohler.extract_episodes(_stack(a, b), 0.1)
    got = sorted((int(s), int(n), bool(f)) for s, n, f in zip(eps.segment, eps.duration, eps.failed))
    assert got == [(0, 1, False), (0, 1, True), (1, 6, False)]


def test_kaplan_meier_textbook():
    t = np.array([1, 2, 2, 3, 4, 5])
    e = np.array([1, 1, 0, 1, 0, 1])
    u, S = wohler.kaplan_meier(t, e)
    assert np.allclose(S, [5 / 6, 5 / 6 * 4 / 5, 5 / 6 * 4 / 5 * 2 / 3, 5 / 6 * 4 / 5 * 2 / 3, 0.0])
    assert wohler.km_median(t, e) == 3
    assert np.isnan(wohler.km_median(np.array([1, 2, 3]), np.array([1, 0, 0])))


def test_km_without_censoring_is_lower_median():
    t = np.arange(1, 12)
    assert wohler.km_median(t, np.ones_like(t)) == 6


def test_basquin_slope_two_on_driftless_brownian_motion():
    rng = np.random.default_rng(5)
    S, T = 200, 40_000
    sig = np.exp(rng.uniform(np.log(0.003), np.log(0.012), S))
    logp = np.vstack([np.zeros(S), np.cumsum(sig * rng.standard_normal((T - 1, S)), axis=0)])
    stack = SegmentStack(logp, np.arange(S), np.full(S, T))
    eps = wohler.extract_episodes(stack, 0.2)
    true_amp = dataclasses.replace(eps, sigma=sig[eps.segment])
    fit_true = wohler.fit_basquin(true_amp, min_life=1)
    assert 1.85 < fit_true.m < 2.02
    k = 2.0
    eps_k = wohler.extract_episodes(SegmentStack(logp * k, stack.ticker, stack.length), 1 - np.exp(-k * eps.D))
    assert np.array_equal(eps_k.duration, eps.duration)
    assert wohler.fit_basquin(eps, min_life=20).m == pytest.approx(fit_true.m, abs=0.1)


def test_bootstrap_ci_contains_estimate():
    p = data.synthetic_panel(30, 1000, seed=2)
    stack = data.stack_segments(p, data.segment_panel(p, {}))
    eps = wohler.extract_episodes(stack, 0.1)
    fit = wohler.fit_basquin(eps)
    lo, hi, ms = wohler.bootstrap_m(eps, n_boot=60)
    assert lo < fit.m < hi and np.isfinite(ms).mean() > 0.9


def test_gbm_benchmark_preserves_geometry():
    p = data.synthetic_panel(10, 300, seed=1)
    stack = data.stack_segments(p, data.segment_panel(p, {}))
    sim = wohler.simulate_gbm_like(stack, 0.0, np.random.default_rng(0))
    assert np.array_equal(np.isnan(sim.logp), np.isnan(stack.logp))
    assert np.allclose(np.nanstd(sim.returns, axis=0), np.nanstd(stack.returns, axis=0), rtol=0.15)
