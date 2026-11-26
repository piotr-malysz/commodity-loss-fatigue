import numpy as np
import pytest

from zmeczenie import falki

P = np.geomspace(8, 200, 20)


def test_cwt_matches_direct_integral():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(600)
    fc, fb, period, b = 1.0, 2.0, 25.0, 300
    W = falki.morlet_cwt(x, [period], fc=fc, fb=fb).coef[0, b]
    a = period * fc
    t = np.arange(x.size)
    u = (t - b) / a
    psi_conj = np.exp(-2j * np.pi * fc * u) * np.exp(-(u**2) / fb) / np.sqrt(np.pi * fb)
    direct = np.sum((x - x.mean()) * psi_conj) / np.sqrt(a)
    assert W == pytest.approx(direct, rel=1e-6, abs=1e-9)


def test_sinusoid_peaks_at_its_period():
    t = np.arange(2000)
    x = np.sin(2 * np.pi * t / 40)
    periods = np.geomspace(10, 160, 81)
    cw = falki.morlet_cwt(x, periods)
    power = np.where(cw.reliable(), cw.power(), 0).sum(axis=1)
    assert periods[np.argmax(power)] == pytest.approx(40, rel=0.05)


def test_lag_recovery_sign_and_size():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1259)
    pc = falki.phase_coherence(x, np.roll(x, 3), P, n_surrogates=0)
    assert np.nanmedian(pc.lag) == pytest.approx(3.0, abs=0.05)
    assert np.all(np.abs(pc.lag - 3.0) < 0.35)
    pc_rev = falki.phase_coherence(np.roll(x, 3), x, P, n_surrogates=0)
    assert np.nanmedian(pc_rev.lag) == pytest.approx(-3.0, abs=0.05)


def test_level_lags_velocity_by_quarter_cycle():
    x = np.random.default_rng(2).standard_normal(1259)
    per = P[P < 90]
    pc = falki.phase_coherence(x, np.cumsum(x), per, n_surrogates=0)
    err = np.abs(np.degrees(pc.phase) - (90 - 180 / per))
    assert np.median(err) < 2 and err.max() < 8


def test_surrogates_reject_independent_noise():
    rng = np.random.default_rng(3)
    pc = falki.phase_coherence(rng.standard_normal(1259), rng.standard_normal(1259), P, n_surrogates=100)
    assert pc.significant.sum() <= 2


def test_phase_surrogate_keeps_spectrum():
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.standard_normal(512))
    s = falki.phase_surrogate(x, rng)
    assert np.allclose(np.abs(np.fft.rfft(x - x.mean())), np.abs(np.fft.rfft(s - s.mean())))
    assert not np.allclose(x, s)


def test_wrap():
    assert np.allclose(falki.wrap([0, np.pi, -np.pi, 3 * np.pi / 2]), [0, np.pi, np.pi, -np.pi / 2])


def test_nan_rejected():
    with pytest.raises(ValueError):
        falki.morlet_cwt(np.array([1.0, np.nan, 2.0]), [8])
