import numpy as np
import pandas as pd
import pytest

from market_fatigue import data, phase, phase_search
from market_fatigue.data import Panel
from market_fatigue.spread import cs_alpha


def _diffusion_panel(spread=0.0, T=1200, K=16, steps=390, sigma=0.015, seed=0, down_bias=1.0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, steps, K)) * sigma / np.sqrt(steps)
    z = np.where(z < 0, z * down_bias, z)
    path = np.log(50.0) + np.cumsum(z.reshape(T * steps, K), axis=0).reshape(T, steps, K)
    trade = path + spread / 2 * rng.choice([-1.0, 1.0], size=path.shape)
    return Panel(pd.bdate_range("2010-01-04", periods=T), np.array([f"S{k}" for k in range(K)]),
                 np.exp(trade[:, 0]), np.exp(trade.max(axis=1)), np.exp(trade.min(axis=1)), np.exp(trade[:, -1]))


def test_polar_identity_recovers_corwin_schultz():
    rng = np.random.default_rng(0)
    beta, gamma = rng.uniform(1e-6, 1e-2, 5000), rng.uniform(1e-6, 1e-2, 5000)
    A, phi = phase.polar(beta, gamma)
    assert np.allclose(phase.alpha_from_polar(A, phi), cs_alpha(beta, gamma), atol=1e-13)
    assert np.allclose(A**2, beta + gamma)


def test_pi_over_4_is_the_diffusion_direction():
    p = _diffusion_panel(spread=0.0)
    seg = data.segment_panel(p, {})
    b, g = phase.cs_vector(p, seg, overnight=False)
    phi0 = np.degrees(phase.polar(np.nanmean(b), np.nanmean(g))[1])
    assert abs(phi0) < 0.5

    q = _diffusion_panel(spread=0.01)
    segq = data.segment_panel(q, {})
    b, g = phase.cs_vector(q, segq, overnight=False)
    A, phi = phase.polar(np.nanmean(b), np.nanmean(g))
    assert np.degrees(phi) < -1.0
    assert phase.alpha_from_polar(A, phi) == pytest.approx(0.01, rel=0.25)


def test_direction_phase_sign():
    p = _diffusion_panel(down_bias=1.5, T=600)
    seg = data.segment_panel(p, {})
    ang = phase.direction_phase(p, seg, 22)
    assert np.nanmedian(ang) > 0.02
    sym = phase.direction_phase(_diffusion_panel(T=600), data.segment_panel(_diffusion_panel(T=600), {}), 22)
    assert abs(np.nanmedian(sym)) < 0.02


def test_cycle_resultant_recovers_position_in_cycle():
    T, P = 900, 63
    x = np.ones((T, 3))
    x[::P, 0] = 12.0
    C = phase.cycle_resultant(x)
    for t in (882, 890, 899):
        k0 = t - 882
        assert np.angle(C[t, 0] * np.exp(2j * np.pi * k0 / P)) == pytest.approx(0.0, abs=0.05)
    assert abs(C[899, 0]) > 0.1 and abs(C[899, 1]) < 1e-9
    x2 = x.copy()
    x2[700:, 0] = 1.0
    assert np.allclose(phase.cycle_resultant(x2)[:700], C[:700], equal_nan=True)


def test_seasonal_index_sees_quarterly_spikes_and_is_causal():
    dates = pd.bdate_range("2012-01-02", periods=1300)
    x = np.ones((1300, 2))
    spike_dates = pd.date_range("2012-02-01", periods=24, freq="91D")
    idx = np.searchsorted(dates.values, spike_dates.values)
    idx = idx[idx < 1300]
    x[idx, 0] = 15.0
    fwd = phase.seasonal_index(x, dates, 21, forward=True, quarters=4)
    nxt = idx[idx > 900][0]
    assert fwd[nxt - 10, 0] > 1.4
    assert fwd[nxt + 5, 0] == pytest.approx(1.0, abs=0.01)
    assert np.allclose(fwd[600:, 1], 1.0)
    back = phase.seasonal_index(x, dates, 22, forward=False, quarters=4)
    assert back[nxt + 5, 0] > 1.4
    x2 = x.copy()
    x2[1000:] = 7.0
    assert np.allclose(phase.seasonal_index(x2, dates, 21, forward=True, quarters=4)[:1000], fwd[:1000], equal_nan=True)


def test_phase_columns_are_causal():
    p = data.synthetic_panel(24, 1300, seed=5)
    seg = data.segment_panel(p, {})
    r = np.vstack([np.full((1, 24), np.nan), np.diff(np.log(p.close), axis=0)])
    c1 = phase.phase_columns(p, seg, r=r)
    t0 = 1000
    scale = np.ones((1300, 1))
    scale[t0 + 1:] = 1.0 + 0.3 * np.random.default_rng(1).random((1300 - t0 - 1, 1))
    q = Panel(p.dates, p.tickers, p.open, p.high * scale, p.low / scale, p.close)
    r2 = r.copy()
    r2[t0 + 1:] *= 2.0
    c2 = phase.phase_columns(q, seg, r=r2)
    assert set(c1) == set(c2) and len(c1) >= 15
    for k in c1:
        assert np.allclose(c1[k][: t0 + 1], c2[k][: t0 + 1], equal_nan=True), k
        assert np.isfinite(c1[k][900:]).mean() > 0.8, k


def test_true_range_is_at_least_session_range():
    p = data.synthetic_panel(10, 400, seed=2)
    seg = data.segment_panel(p, {})
    tr = phase_search.true_range_columns(p, seg)["ln_tr_1"]
    with np.errstate(invalid="ignore", divide="ignore"):
        pk = 0.5 * np.log(np.log(p.high / p.low) ** 2 / (4 * np.log(2)))
    m = np.isfinite(tr) & np.isfinite(pk)
    assert m.sum() > 3000 and np.all(tr[m] >= pk[m] - 1e-12)


def test_qualification_rule():
    def row(v, z, h, lo, hi):
        return dict(variant=v, set=z, H=h, gain_har=(lo + hi) / 2, lo_har=lo, hi_har=hi)
    rows = []
    for z in "AB":
        rows += [row("good", z, 21, 0.001, 0.003), row("good", z, 63, 0.001, 0.002), row("good", z, 126, -0.001, 0.002)]
        rows += [row("one set only", z, 21, 0.001, 0.003), row("one set only", z, 126, -0.001, 0.002),
                 row("one set only", z, 63, *((0.001, 0.002) if z == "A" else (-0.001, 0.002)))]
        rows += [row("with a loss", z, 21, 0.001, 0.003), row("with a loss", z, 63, 0.001, 0.002),
                 row("with a loss", z, 126, -0.004, -0.001)]
    q = phase_search.qualifies(pd.DataFrame(rows))
    assert q.loc["good", "passes"] and not q.loc["one set only", "passes"] and not q.loc["with a loss", "passes"]
