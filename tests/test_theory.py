import numpy as np
import pytest

from market_fatigue.theory import (
    drawdown_depth, ewma_sigma, expected_drawdown_time, fatigue_limit, miner_damage,
)


def test_driftless_limit_is_basquin_m2():
    s = np.array([0.005, 0.01, 0.02, 0.05])
    D = drawdown_depth(0.2)
    assert np.allclose(expected_drawdown_time(s, D, 0.0), D**2 / s**2, rtol=1e-12)


def test_matches_closed_form():
    s, D, mu = 0.015, drawdown_depth(0.2), 4e-4
    closed = s**2 / (2 * mu**2) * (np.exp(2 * mu * D / s**2) - 1) - D / mu
    assert expected_drawdown_time(s, D, mu) == pytest.approx(closed, rel=1e-10)


def test_stable_branch_switch():
    from market_fatigue.theory import _excess_factor
    x = np.array([-1e-3 - 1e-12, -1e-3 + 1e-12, 1e-3 - 1e-12, 1e-3 + 1e-12, 1e-8, -1e-8])
    f = _excess_factor(x)
    assert abs(f[0] - f[1]) < 1e-11 and abs(f[2] - f[3]) < 1e-11
    assert np.allclose(f[4:], 1.0, atol=1e-8)


def test_negative_drift_low_vol_limit_is_D_over_mu():
    D, mu = drawdown_depth(0.2), -1e-3
    assert expected_drawdown_time(1e-6, D, mu) == pytest.approx(D / abs(mu), rel=1e-3)


def test_fatigue_limit_reference_values():
    D = drawdown_depth(0.20)
    mu = 0.107 / 252
    sig = fatigue_limit(mu, D)
    assert sig == pytest.approx(0.0137, abs=1e-4)
    assert sig * np.sqrt(252) == pytest.approx(0.218, abs=1e-3)
    assert D**2 / 0.0111**2 == pytest.approx(404, abs=1)


def test_monte_carlo_first_passage():
    rng = np.random.default_rng(7)
    sigma, mu, D, dt, n_paths = 1.0, 0.3, 1.0, 1e-3, 4000
    x = np.zeros(n_paths)
    peak = np.zeros(n_paths)
    tau = np.full(n_paths, np.nan)
    alive = np.ones(n_paths, bool)
    t = 0
    while alive.any() and t < 200_000:
        t += 1
        k = np.flatnonzero(alive)
        x[k] += mu * dt + sigma * np.sqrt(dt) * rng.standard_normal(k.size)
        peak[k] = np.maximum(peak[k], x[k])
        hit = k[peak[k] - x[k] >= D]
        tau[hit] = t * dt
        alive[hit] = False
    D_eff = D + 0.5826 * sigma * np.sqrt(dt)
    theory = float(expected_drawdown_time(sigma, D_eff, mu))
    se = np.nanstd(tau) / np.sqrt(n_paths)
    assert abs(np.nanmean(tau) - theory) < 4 * se


def test_miner_damage_equals_realized_variance_budget():
    r = np.random.default_rng(0).normal(0, 0.01, 500)
    L = 0.2
    assert np.allclose(miner_damage(r, L), np.cumsum(r**2) / drawdown_depth(L) ** 2)


def test_positive_drift_heals_low_amplitude():
    r = np.full(100, 0.001)
    assert miner_damage(r, 0.2, mu=4e-4)[-1] < 0.01 * miner_damage(r, 0.2)[-1]


def test_ewma_uses_only_past():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 50)
    shocked = r.copy()
    shocked[30] = 0.1
    a, b = ewma_sigma(r), ewma_sigma(shocked)
    assert np.array_equal(a[:31], b[:31]) and b[31] > a[31]


def test_invalid_L():
    with pytest.raises(ValueError):
        drawdown_depth(1.0)
