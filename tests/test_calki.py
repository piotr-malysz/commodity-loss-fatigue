import numpy as np
import pytest

from zmeczenie import calki, dane, falki, prognoza


@pytest.mark.parametrize("kind", ["morlet", "paul", "dog", "haar"])
def test_wavelets_causal_and_admissible(kind):
    h, off, c = falki.kernel(kind, 40)
    assert off == 0 and abs(h.sum()) < 1e-10 and c > 0


@pytest.mark.parametrize("kind", ["morlet", "paul", "dog", "haar"])
def test_wavelets_are_band_pass_around_period(kind):
    t = np.arange(8000)
    Ps = np.array([10.0, 20.0, 40.0, 80.0, 320.0])
    e = []
    for P0 in Ps:
        W, c = falki.integral_transform(np.sin(2 * np.pi * t / P0), [40.0], kind)
        e.append(np.mean(np.abs(W[0, 2000:]) ** 2) / c[0])
    e = np.array(e)
    assert e[2] > e[0] and e[2] > e[-1] and Ps[np.argmax(e)] in (40.0, 80.0)


def test_laplace_is_low_pass():
    t = np.arange(8000)
    e = [np.mean(np.abs(falki.integral_transform(np.sin(2 * np.pi * t / P), [40.0], "laplace")[0][0, 2000:]) ** 2)
         for P in (10.0, 40.0, 320.0)]
    assert e[0] < e[1] < e[2]


@pytest.fixture(scope="module")
def small():
    p = dane.synthetic_panel(20, 1400, seed=7, spread_median=0.01)
    seg = dane.segment_panel(p, {})
    return p, seg, prognoza.build_features(p, seg)


def test_phase_spread_is_rotated_alpha_in_linear_regime(small):
    p, seg, _ = small
    S, ok = calki.phase_spread(p, seg)
    A, _ = calki.phase_spread(p, seg, rotate=False, tanh=False)
    small_a = ok & (np.abs(A) < 0.05)
    assert np.allclose(S[small_a], (A * calki.ROTATION)[small_a], rtol=1e-3, atol=1e-7)
    dev = np.angle(S[small_a & (A > 0)]) - np.pi / 4
    assert np.all(np.abs(dev) <= np.abs(A[small_a & (A > 0)]) ** 2 / 6 + 1e-12)


def test_rotation_does_not_change_energy_features(small):
    p, seg, f = small
    S, ok = calki.phase_spread(p, seg)
    A, _ = calki.phase_spread(p, seg, rotate=False, tanh=False)
    alive = np.isfinite(f.logp)
    fs = calki.integral_features(S, alive, 21, "paul")
    fa = calki.integral_features(A.astype(complex), alive, 21, "paul")
    for k in fs:
        if "lnE" in k:
            m = np.isfinite(fs[k]) & np.isfinite(fa[k])
            assert np.corrcoef(fs[k][m], fa[k][m])[0, 1] > 0.9999


def test_integral_features_are_causal(small):
    p, seg, f = small
    t0 = 1000
    rng = np.random.default_rng(3)
    T, K = p.shape
    walk = np.zeros((T, K))
    walk[t0 + 1 :] = np.cumsum(rng.normal(0, 0.01, (T - t0 - 1, K)), axis=0)
    q = dane.Panel(p.dates, p.tickers, **{n: getattr(p, n) * np.exp(walk) for n in dane.FIELDS})
    seg_q = dane.segment_panel(q, {})
    S, _ = calki.phase_spread(p, seg)
    Sq, _ = calki.phase_spread(q, seg_q)
    alive = np.isfinite(f.logp)
    for kind in falki.KERNELS:
        a = calki.integral_features(S, alive, 21, kind)
        b = calki.integral_features(Sq, alive, 21, kind)
        for k in a:
            assert np.allclose(a[k][: t0 + 1], b[k][: t0 + 1], equal_nan=True), (kind, k)


def test_integrals_backtest_runs(small):
    p, seg, f = small
    bt = calki.run_integrals_backtest(p, seg, f, 0.10, 21, burn_in=700)
    assert {"logit σ", "Paul", "Laplace", "logit σ_HL (diagnostyka)"} <= set(bt.p)
    c = bt.compare("Paul", "logit σ", level=0.99)
    assert c["ci95"][0] <= c["delta_ll"] <= c["ci95"][1]
