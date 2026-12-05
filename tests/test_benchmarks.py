import numpy as np
import pytest

from market_fatigue import benchmarks, data, forecast, search


@pytest.fixture(scope="module")
def small():
    p = data.synthetic_panel(20, 1400, seed=12, spread_median=1e-5)
    seg = data.segment_panel(p, {})
    return p, seg, forecast.build_features(p, seg)


def test_garch_t_is_causal_positive_and_close_to_realized(small):
    _, _, f = small
    g = benchmarks.garch_t_forecast(f.r, 21, refit=252, start=400)
    t0 = 1000
    r2 = f.r.copy()
    r2[t0 + 1:] *= 3.0
    g2 = benchmarks.garch_t_forecast(r2, 21, refit=252, start=400)
    assert np.allclose(g[: t0 + 1], g2[: t0 + 1], equal_nan=True)
    ok = np.isfinite(g) & np.isfinite(f.sigma60)
    assert np.all(g[ok] > 0)
    assert np.median(g[ok] / f.sigma60[ok]) == pytest.approx(1.0, abs=0.2)


def test_idio_beta_recovers_a_one_factor_model():
    rng = np.random.default_rng(1)
    T, K = 1500, 40
    m = 0.01 * rng.standard_normal(T)
    beta = rng.uniform(0.5, 1.5, K)
    r = m[:, None] * beta + 0.015 * rng.standard_normal((T, K))
    b, idio = benchmarks.idio_beta(r)
    est = np.nanmedian(b[600:], axis=0)
    assert np.corrcoef(est, beta)[0, 1] > 0.95
    assert np.nanmedian(idio[600:]) == pytest.approx(0.015, rel=0.1)


def test_run_task_adds_parameter_free_theory_forecasts(small):
    p, seg, f = small
    bank = search.build_bank(p, seg, f)
    res = benchmarks.run_task(p, seg, f, bank, 0.10, 21)
    bt = res.bt
    for name in benchmarks.NO_FIT + tuple(benchmarks.SPECS):
        assert name in bt.p and bt.p[name].shape == bt.y.shape
        assert np.all((bt.p[name] > 0) & (bt.p[name] < 1))
    txt = benchmarks.format_report({"synthetic": [res]})
    assert "theory(GARCH-t), no fit" in txt
