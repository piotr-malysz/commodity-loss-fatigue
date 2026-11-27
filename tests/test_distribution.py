import numpy as np
import pytest

from market_fatigue.theory import (
    DISCRETE_SHIFT, drawdown_cdf, drawdown_laplace, drawdown_quantile, effective_depth,
    expected_drawdown_time,
)


def test_cdf_matches_exact_exit_time_series():
    t = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0])
    k = np.arange(400)[:, None]
    surv = 4 / np.pi * np.sum((-1.0) ** k / (2 * k + 1) * np.exp(-((2 * k + 1) ** 2) * np.pi**2 * t / 8), axis=0)
    assert np.allclose(drawdown_cdf(t, 1.0, 1.0, 0.0), 1 - surv, atol=1e-9)


@pytest.mark.parametrize("mu", [-0.3, 0.0, 0.2, 0.8])
def test_laplace_mean_equals_closed_form(mu):
    h = 1e-6
    mean = -(drawdown_laplace(h, 1.0, 1.0, mu).real - drawdown_laplace(-h, 1.0, 1.0, mu).real) / (2 * h)
    assert mean == pytest.approx(float(expected_drawdown_time(1.0, 1.0, mu)), rel=1e-6)


def test_cdf_monotone_and_scale_invariant():
    t = np.linspace(1, 400, 50)
    c = drawdown_cdf(t, 0.01, 0.2, 2e-4)
    assert np.all(np.diff(c) >= -1e-12) and 0 <= c[0] < c[-1] <= 1
    assert drawdown_cdf(100, 0.01, 0.2) < drawdown_cdf(100, 0.02, 0.2)


def test_median_factor_driftless():
    assert float(drawdown_quantile(0.5, 1.0, 1.0)) == pytest.approx(0.7575, abs=1e-3)


@pytest.mark.parametrize("d, mu", [(5, 0.0), (10, 0.0), (10, 0.02)])
def test_discrete_shift_matches_daily_random_walk(d, mu):
    rng = np.random.default_rng(d)
    n = 6000
    x = np.zeros(n)
    peak = np.zeros(n)
    tau = np.zeros(n)
    alive = np.ones(n, bool)
    t = 0
    while alive.any():
        t += 1
        i = np.flatnonzero(alive)
        x[i] += mu + rng.standard_normal(i.size)
        peak[i] = np.maximum(peak[i], x[i])
        hit = i[peak[i] - x[i] >= d]
        tau[hit] = t
        alive[hit] = False
    De = float(effective_depth(d, 1.0))
    assert De == pytest.approx(d + DISCRETE_SHIFT)
    se = tau.std() / np.sqrt(n)
    assert abs(tau.mean() - float(expected_drawdown_time(1.0, De, mu))) < 4 * se
    assert np.median(tau) == pytest.approx(float(drawdown_quantile(0.5, 1.0, De, mu)), rel=0.04)
    assert float(expected_drawdown_time(1.0, d, mu)) < tau.mean() - 6 * se
