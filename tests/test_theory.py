import numpy as np
import pytest

from lossfatigue import theory


def test_a_random_walk_has_a_woehler_curve_with_a_slope_of_two():
    s = np.array([0.005, 0.01, 0.02, 0.05])
    depth = theory.drawdown_depth(0.2)
    assert np.allclose(theory.expected_life(s, depth), depth**2 / s**2, rtol=1e-12)


def test_the_mean_life_matches_the_closed_form_with_drift():
    s, depth, mu = 0.015, theory.drawdown_depth(0.2), 4e-4
    closed = s**2 / (2 * mu**2) * (np.exp(2 * mu * depth / s**2) - 1) - depth / mu
    assert theory.expected_life(s, depth, mu) == pytest.approx(closed, rel=1e-10)
    assert theory.expected_life(1e-6, depth, -1e-3) == pytest.approx(depth / 1e-3, rel=1e-3)


def test_the_series_for_a_small_drift_joins_the_formula():
    x = np.array([-1e-3 - 1e-12, -1e-3 + 1e-12, 1e-3 - 1e-12, 1e-3 + 1e-12, 1e-8, -1e-8])
    f = theory._excess_factor(x)
    assert abs(f[0] - f[1]) < 1e-11
    assert abs(f[2] - f[3]) < 1e-11
    assert np.allclose(f[4:], 1.0, atol=1e-8)


def test_life_takes_off_below_the_endurance_limit():
    depth, mu = theory.drawdown_depth(0.1), 0.05 / 252
    limit = theory.endurance_limit(mu, depth)
    gain = [theory.expected_life(k * limit, depth, mu) / theory.expected_life(k * limit, depth) for k in (2, 1, 0.5)]
    assert gain[0] < 1.1
    assert gain[1] == pytest.approx(2 * (np.e - 2))
    assert gain[2] > 5
    assert theory.endurance_limit(-mu, depth) == 0


def test_the_chance_to_break_agrees_with_simulated_walks():
    rng = np.random.default_rng(7)
    s, depth, mu = 0.01, 0.08, 2e-4
    path = np.cumsum(mu + s * rng.standard_normal((20000, 126)), axis=1)
    fall = np.maximum(np.maximum.accumulate(path, axis=1), 0) - path
    for sessions in (21, 63, 126):
        real = (fall[:, :sessions].max(axis=1) >= depth).mean()
        chance = theory.failure_chance(sessions, s, theory.effective_depth(depth, s), mu)
        assert chance == pytest.approx(real, abs=0.012)


def test_the_constant_of_the_median_life():
    assert theory.failure_chance(theory.MEDIAN * 1e4, 0.01, 1.0) == pytest.approx(0.5, abs=1e-4)


def test_a_limit_lies_between_nothing_and_everything():
    with pytest.raises(ValueError):
        theory.drawdown_depth(1.0)
