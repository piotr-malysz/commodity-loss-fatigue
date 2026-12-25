import numpy as np
import pytest

from lossfatigue import structures


def test_a_beam_bends_with_the_curvature_of_the_path():
    t = np.arange(400, dtype=float)[:, None]
    vol = np.full(t.shape, 0.01)
    up, down, straight = (structures.beam_curvature(x, vol)[-1, 0] for x in (1e-5 * t**2, -1e-5 * t**2, 0.001 * t))
    assert up == pytest.approx(2e-5 * 126**2 / 0.01)
    assert down == pytest.approx(-up)
    assert abs(straight) < 1e-6


def test_cable_and_column_follow_their_formulas():
    path = np.r_[np.linspace(0.0, -0.3, 100), np.linspace(-0.3, 0.2, 200)][:, None]
    vol = np.full(path.shape, 0.01)
    since_high, fall, since_low, rise = (x[-1:] for x in structures.excursions(path))
    assert (since_high.item(), since_low.item()) == (0, 199)
    assert rise.item() == pytest.approx(0.5)
    assert structures.euler_load(vol[-1:], since_low, rise).item() == pytest.approx(np.log1p(50 * 199**2 / np.pi**2))
    # at the high the sag is zero; a quarter of a day's volatility is the least that counts
    assert structures.cable_tension(vol[-1:], since_high, fall).item() == pytest.approx(np.log(1e-4 / (8 * 0.0025)))


def test_a_stiff_spring_swings_faster():
    rng = np.random.default_rng(4)
    stiff = np.zeros(900)
    for t in range(1, 900):
        stiff[t] = 0.5 * stiff[t - 1] + 0.01 * rng.standard_normal()
    path = np.column_stack([stiff, np.cumsum(0.01 * rng.standard_normal(900))])
    frequency, crossings = structures.natural_frequency(path)
    assert frequency[-1, 0] > frequency[-1, 1]
    assert crossings[-1, 0] > crossings[-1, 1]


def test_formulas_do_not_see_the_future():
    rng = np.random.default_rng(3)
    path, t = np.cumsum(0.01 * rng.standard_normal((900, 3)), axis=0), 600
    later = path.copy()
    later[t + 1:] -= 0.5
    vol = np.full(path.shape, 0.01)
    for f in (lambda x: (structures.beam_curvature(x, vol),), structures.excursions, structures.natural_frequency):
        for a, b in zip(f(path), f(later), strict=True):
            assert np.allclose(a[:t + 1], b[:t + 1], equal_nan=True)
