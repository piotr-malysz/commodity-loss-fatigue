import numpy as np
import pytest

from zmeczenie import dane, falki, morlet, prognoza


def test_causal_kernel_is_one_sided_and_admissible():
    h, off, c = falki.morlet_kernel(40, causal=True)
    assert off == 0 and abs(h.sum()) < 1e-12 and c > 0
    h2, off2, _ = falki.morlet_kernel(40, causal=False)
    assert off2 == (h2.size - 1) // 2 and np.allclose(h2[off2:], np.conj(h2[off2::-1]))


def test_two_sided_filter_equals_note_integral():
    x = np.random.default_rng(0).standard_normal(3000)
    W, _ = falki.morlet_filter(x - x.mean(), [30.0], causal=False, truncate=6.0)
    ref = falki.morlet_cwt(x, [30.0]).coef[0]
    assert np.allclose(W[0, 500:-500], ref[500:-500], rtol=1e-6, atol=1e-6)


def test_energy_normalisation_white_noise():
    x = np.random.default_rng(1).normal(0, 0.02, 200_000)
    for P in (8.0, 63.0):
        W, c = falki.morlet_filter(x, [P])
        assert np.mean(np.abs(W[0, 2000:]) ** 2) / c[0] == pytest.approx(0.02**2, rel=0.05)


def test_causal_filter_peaks_at_its_period():
    t = np.arange(6000)
    x = np.sin(2 * np.pi * t / 40)
    P = np.array([20.0, 30.0, 40.0, 55.0, 80.0])
    W, c = falki.morlet_filter(x, P)
    e = (np.abs(W[:, 1000:]) ** 2).mean(axis=1)
    assert P[np.argmax(e)] == 40.0


@pytest.fixture(scope="module")
def small():
    p = dane.synthetic_panel(20, 1400, seed=21)
    seg = dane.segment_panel(p, {})
    return p, seg, prognoza.build_features(p, seg)


def _perturb_after(p, t0):
    rng = np.random.default_rng(5)
    T, K = p.shape
    walk = np.zeros((T, K))
    walk[t0 + 1 :] = np.cumsum(rng.normal(0, 0.01, (T - t0 - 1, K)), axis=0)
    return dane.Panel(p.dates, p.tickers, **{n: getattr(p, n) * np.exp(walk) for n in dane.FIELDS})


def test_causal_features_do_not_see_future_but_two_sided_do(small):
    p, seg, f = small
    t0, H = 1000, 21
    q = _perturb_after(p, t0)
    g = prognoza.build_features(q, dane.segment_panel(q, {}))
    a, b = morlet.morlet_features(f, H), morlet.morlet_features(g, H)
    for k in a:
        assert np.allclose(a[k][: t0 + 1], b[k][: t0 + 1], equal_nan=True), k
    a2 = morlet.morlet_features(f, H, causal=False)
    b2 = morlet.morlet_features(g, H, causal=False)
    leaked = [k for k in a2 if not np.allclose(a2[k][: t0 + 1], b2[k][: t0 + 1], equal_nan=True)]
    assert leaked, "dwustronna całka powinna zależeć od przyszłości"


def test_morlet_backtest_runs(small):
    _, _, f = small
    bt = morlet.run_morlet_backtest(f, 0.10, 21, burn_in=700)
    assert {morlet.MAIN, "logit σ", "σ + MORLET"} <= set(bt.p)
    assert np.isfinite(bt.compare(morlet.MAIN, "logit σ")["delta_ll"])
