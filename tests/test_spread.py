import numpy as np
import pytest

from market_fatigue import data, spread


@pytest.fixture(scope="module")
def wide():
    return data.synthetic_panel(40, 800, seed=3, spread_median=0.01, spread_dispersion=0.0,
                                jump_rate=0, return_spread=True)


def test_tanh_lemma():
    a = np.linspace(-0.2, 0.2, 101)
    assert np.allclose(spread.alpha_to_spread(a), 2 * (np.exp(a) - 1) / (1 + np.exp(a)), atol=1e-15)
    assert np.allclose(spread.spread_to_alpha(spread.alpha_to_spread(a)), a)


def test_tanh_is_odd_sign_is_phase():
    a = np.linspace(0.001, 0.1, 10)
    assert np.allclose(spread.alpha_to_spread(-a), -spread.alpha_to_spread(a))


def test_alpha_simplification_is_exact():
    rng = np.random.default_rng(0)
    b, g = rng.uniform(0, 1e-3, 1000), rng.uniform(0, 1e-3, 1000)
    assert np.allclose(spread.cs_alpha(b, g), spread.cs_alpha_original(b, g), rtol=1e-12, atol=1e-15)


def test_edge_recovers_rms_spread(wide):
    p, S = wide
    truth = np.sqrt(np.mean(S[1:] ** 2))
    assert spread.edge(p.open, p.high, p.low, p.close) == pytest.approx(truth, rel=0.05)
    assert np.nanmean(spread.edge(p.open, p.high, p.low, p.close, axis=1)) == pytest.approx(truth, rel=0.05)


def test_abdi_ranaldo_pooled_moments_recover_spread(wide):
    p, S = wide
    pooled = spread.signed_sqrt(np.nanmean(spread.ar_moments(p.high, p.low, p.close)))
    assert pooled == pytest.approx(np.sqrt(np.mean(S[1:] ** 2)), rel=0.10)


def test_overnight_correction_reduces_cs_bias(wide):
    p, _ = wide
    raw = np.nanmean(spread.corwin_schultz_aggregated(p.high, p.low, p.close, overnight=False))
    fixed = np.nanmean(spread.corwin_schultz_aggregated(p.high, p.low, p.close, overnight=True))
    assert fixed > raw


def test_clipping_inflates_mean(wide):
    p, _ = wide
    per_pair = spread.corwin_schultz(p.high, p.low, p.close)
    assert np.nanmean(np.maximum(per_pair, 0)) > np.nanmean(per_pair)
    assert np.nanmean(per_pair < 0) > 0.2


def test_edge_matches_reference_implementation(wide):
    bidask = pytest.importorskip("bidask")
    p, _ = wide
    for k in range(3):
        cols = [a[:, k] for a in (p.open, p.high, p.low, p.close)]
        assert spread.edge(*cols) == pytest.approx(bidask.edge(*cols, sign=True), rel=1e-12)


def test_valid_mask_excludes_pairs(wide):
    p, _ = wide
    valid = np.ones((p.shape[0] - 1, p.shape[1]), bool)
    valid[::2] = False
    beta, _ = spread.cs_moments(p.high, p.low, p.close, valid=valid)
    assert np.isnan(beta[::2]).all() and np.isfinite(beta[1::2]).all()
