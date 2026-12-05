from collections import Counter

import numpy as np
import pytest

from market_fatigue import data, engineering, forecast


def test_rainflow_reproduces_the_astm_e1049_example():
    c = Counter()
    for r, n in engineering.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        c[r] += n
    assert dict(c) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_turning_points_are_known_one_session_later():
    x = np.array([0.0, 1.0, 2.0, 1.0, 1.0, 3.0, 2.0])
    pts, known = engineering.turning_points(x)
    assert list(pts) == [0.0, 2.0, 1.0, 3.0]
    assert list(known) == [0, 3, 5, 6]


@pytest.fixture(scope="module")
def small():
    p = data.synthetic_panel(15, 900, seed=3)
    seg = data.segment_panel(p, {})
    return forecast.build_features(p, seg)


def test_rainflow_features_are_causal(small):
    f = small
    a = engineering.rainflow_features(f)
    g = forecast.Features(**{**f.__dict__, "logp": f.logp.copy()})
    t0 = 600
    g.logp[t0 + 1:] += np.cumsum(np.full((g.logp.shape[0] - t0 - 1, g.logp.shape[1]), 0.05), axis=0)
    b = engineering.rainflow_features(g)
    for k in a:
        assert np.allclose(a[k][:t0], b[k][:t0], equal_nan=True)


def test_miner_resets_after_a_failure():
    p = data.synthetic_panel(5, 600, seed=1)
    seg = data.segment_panel(p, {})
    f = forecast.build_features(p, seg)
    f.logp[:, 0] = np.r_[np.linspace(0, 0.3, 300), np.linspace(0.3, -0.1, 300)]
    out = engineering.miner_since_failure(f, 0.2)
    age = np.expm1(out["ln_age"][:, 0])
    first_fail = np.flatnonzero(np.maximum.accumulate(f.logp[:, 0]) - f.logp[:, 0] >= -np.log(0.8))[0]
    assert age[first_fail] == pytest.approx(0.0, abs=1e-9)
    assert age[first_fail - 1] == pytest.approx(first_fail - 1)


def _features_with_paths(paths):
    p = data.synthetic_panel(len(paths), len(paths[0]), seed=2)
    seg = data.segment_panel(p, {})
    f = forecast.build_features(p, seg)
    for k, x in enumerate(paths):
        f.logp[:, k] = x
        f.seg[:, k] = 0
        f.sigma60[:, k] = 0.01
    return f


def test_beam_curvature_sign_and_size():
    t = np.arange(400, dtype=float)
    f = _features_with_paths([1e-5 * t * t, -1e-5 * t * t, 0.001 * t])
    c = engineering.beam_curvature(f, w=126)
    assert c[-1, 0] == pytest.approx(2e-5 * 126 * 126 / 0.01, rel=1e-6)
    assert c[-1, 1] == pytest.approx(-c[-1, 0])
    assert abs(c[-1, 2]) < 1e-6


def test_euler_and_cable_follow_their_formulas():
    x = np.r_[np.linspace(0.0, -0.3, 100), np.linspace(-0.3, 0.2, 200)]
    f = _features_with_paths([x])
    span, sag, since_low, rise = engineering._excursions(f)
    assert since_low[-1, 0] == 199 and rise[-1, 0] == pytest.approx(0.5)
    e = engineering.euler_load_ratio(f, since_low, rise)
    assert e[-1, 0] == pytest.approx(np.log1p((0.5 / 0.01) * 199**2 / np.pi**2))
    h = engineering.cable_tension(f, span, sag)
    assert span[-1, 0] == 0 and h[-1, 0] == pytest.approx(np.log(0.01**2 / (8 * 0.0025)))


def test_natural_frequency_is_higher_for_a_stiff_series():
    rng = np.random.default_rng(4)
    n = 900
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.5 * ar[i - 1] + 0.01 * rng.standard_normal()
    walk = np.cumsum(0.01 * rng.standard_normal(n))
    f = _features_with_paths([ar, walk])
    fn, nu0 = engineering.natural_frequency(f)
    assert fn[-1, 0] > fn[-1, 1] and nu0[-1, 0] > nu0[-1, 1]


def test_structural_features_are_causal(small):
    f = small
    a = engineering.structural_features(f)
    g = forecast.Features(**{**f.__dict__, "logp": f.logp.copy()})
    t0 = 600
    g.logp[t0 + 1:] -= 0.5
    b = engineering.structural_features(g)
    for k in a:
        assert np.allclose(a[k][: t0 + 1], b[k][: t0 + 1], equal_nan=True)
