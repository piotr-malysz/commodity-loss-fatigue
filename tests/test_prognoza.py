import json

import numpy as np
import pandas as pd
import pytest

from zmeczenie import dane, prognoza
from zmeczenie.maszyna import Konfiguracja, Maszyna


@pytest.fixture(scope="module")
def small():
    p = dane.synthetic_panel(30, 1400, seed=21)
    seg = dane.segment_panel(p, {})
    return p, seg, prognoza.build_features(p, seg)


def test_trailing_std_matches_pandas():
    r = np.random.default_rng(0).normal(0, 0.01, (300, 3))
    r[100, 1] = np.nan
    ours = prognoza.trailing_std(r, 60)
    ref = pd.DataFrame(r).rolling(60, min_periods=60).std().to_numpy()
    assert np.allclose(ours, ref, equal_nan=True, atol=1e-12)


def test_forward_mean():
    a = np.arange(10.0)[:, None]
    fm = prognoza.forward_mean(a, 3)
    assert fm[0, 0] == pytest.approx((1 + 2 + 3) / 3) and np.isnan(fm[7, 0])


def test_failure_labels_handcrafted():
    D = -np.log(0.9)
    logp = np.array([[0.0], [0.05], [0.05 - D - 0.001], [0.0], [0.0]])
    f = prognoza.Features(*([None] * 1), logp=logp, r=None, seg=np.zeros((5, 1), int),
                          sigma60=None, r2=None, m5=None, m22=None, v252=None, dd=None, mkt_dd=None,
                          spread_z=None, rho_bar=None, mu=None)
    Y = prognoza.failure_labels(f, np.array([0, 1, 2]), 2, D)
    assert list(Y[:, 0]) == [1.0, 1.0, 0.0]


def _perturb_after(p: dane.Panel, t0: int, seed: int = 5) -> dane.Panel:
    rng = np.random.default_rng(seed)
    T, K = p.shape
    walk = np.zeros((T, K))
    walk[t0 + 1 :] = np.cumsum(rng.normal(0, 0.01, (T - t0 - 1, K)), axis=0)
    f = {n: getattr(p, n) * np.exp(walk) for n in dane.FIELDS}
    return dane.Panel(p.dates, p.tickers, **f)


def test_no_lookahead_end_to_end(small):
    p, seg, f = small
    t0 = 1150
    q = _perturb_after(p, t0)
    seg_q = dane.segment_panel(q, {})
    g = prognoza.build_features(q, seg_q)
    for name in ("sigma60", "dd", "mkt_dd", "spread_z", "rho_bar", "mu", "v252"):
        a, b = getattr(f, name)[: t0 + 1], getattr(g, name)[: t0 + 1]
        assert np.allclose(a, b, equal_nan=True), name
    H = 21
    assert np.allclose(prognoza.har_forecast(f, H)[: t0 + 1], prognoza.har_forecast(g, H)[: t0 + 1], equal_nan=True)
    kw = dict(step=5, refit=63, burn_in=700, val_days=200)
    a = prognoza.run_backtest(f, 0.10, H, **kw)
    b = prognoza.run_backtest(g, 0.10, H, **kw)
    ma, mb = a.origin < t0 - H, b.origin < t0 - H
    assert ma.sum() > 1000 and np.array_equal(a.origin[ma], b.origin[mb])
    for m in a.p:
        assert np.allclose(a.p[m][ma], b.p[m][mb]), m


def _fake_vix(p: dane.Panel, seed: int = 3) -> np.ndarray:
    r = np.nan_to_num(np.diff(np.log(p.close), axis=0, prepend=np.nan)).mean(axis=1)
    s = pd.Series(r).rolling(22, min_periods=5).std().bfill().to_numpy()
    noise = np.exp(np.random.default_rng(seed).normal(0, 0.1, r.size))
    return 100 * np.sqrt(252) * 1.2 * s * noise


def test_load_series_alignment(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=10)
    src = pd.DataFrame({"date": dates.delete([3, 6, 7, 8]), "close": np.arange(6.0) + 10})
    f = tmp_path / "vix.csv"
    src.to_csv(f, index=False)
    out = dane.load_series(f, dates, max_gap=2)
    assert out[3] == out[2] and out[6] == out[7] == out[5] and np.isnan(out[8]) and out[9] == 15


def test_no_lookahead_with_vix(small):
    p, seg, _ = small
    t0, H = 1150, 21
    vix = _fake_vix(p)
    f = prognoza.build_features(p, seg, vix)
    assert f.has_vix
    q = _perturb_after(p, t0)
    vix_q = vix.copy()
    vix_q[t0 + 1 :] *= 1.7
    g = prognoza.build_features(q, dane.segment_panel(q, {}), vix_q)
    for name in ("vix", "vrp", "sigma_mkt60"):
        assert np.allclose(getattr(f, name)[: t0 + 1], getattr(g, name)[: t0 + 1], equal_nan=True), name
    kw = dict(step=5, refit=63, burn_in=700, val_days=200)
    a = prognoza.run_backtest(f, 0.10, H, **kw)
    b = prognoza.run_backtest(g, 0.10, H, **kw)
    assert prognoza.VIX_MODEL in a.p
    ma, mb = a.origin < t0 - H, b.origin < t0 - H
    for m in a.p:
        assert np.allclose(a.p[m][ma], b.p[m][mb]), m


def test_logistic_recovers_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 2))
    y = (rng.random(20000) < 1 / (1 + np.exp(-(0.5 + 1.5 * X[:, 0] - X[:, 1])))).astype(float)
    b, mu, sd = prognoza.fit_logistic(X, y, ridge=0.0)
    beta = b[1:] / sd
    assert beta == pytest.approx([1.5, -1.0], abs=0.08)


def test_metrics():
    y = np.array([0, 0, 1, 1.0])
    assert prognoza.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert prognoza.auc(np.full(4, 0.5), y) == 0.5
    assert prognoza.log_loss(np.array([0.5]), np.array([1.0]))[0] == pytest.approx(np.log(2))
    mean, (lo, hi), pval = prognoza.block_bootstrap_mean(np.full(50, 0.3), 5)
    assert mean == pytest.approx(0.3) and lo == pytest.approx(0.3) and pval == 0.0


def test_machine_end_to_end(tmp_path):
    p = dane.synthetic_panel(25, 1500, seed=0)
    pd.DataFrame({"date": p.dates, "close": _fake_vix(p)}).to_csv(tmp_path / "vix.csv", index=False)
    cfg = Konfiguracja(out=str(tmp_path), vix_csv=str(tmp_path / "vix.csv"), n_boot=20, gbm_reps=2,
                       surrogates=5, synth_tickers=25, synth_days=1500, zadania=((0.10, 21),), burn_in=600,
                       glowne_zadanie=0)
    w = Maszyna(cfg, log=lambda s: None).run()
    assert w.backtesty and set(prognoza.MODELS) | {prognoza.VIX_MODEL} <= set(w.backtesty[0].p)
    assert any("implikowana" in k for k in w.ex_ante)
    assert {d["benchmark"] for d in w.werdykt()} == set(prognoza.BENCHMARKS)
    for name in ("raport.txt", "wyniki.json", "rys1_wohler.png", "rys4_prognoza.png", "epizody.csv"):
        assert (tmp_path / name).exists(), name
    js = json.loads((tmp_path / "wyniki.json").read_text())
    assert "werdykt" in js and "III. WERDYKT" in w.raport()
