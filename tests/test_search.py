import importlib.util
from pathlib import Path

import numpy as np
import pytest

from market_fatigue import data, forecast, search


@pytest.fixture(scope="module")
def small():
    p = data.synthetic_panel(20, 1400, seed=9, spread_median=0.01)
    seg = data.segment_panel(p, {})
    f = forecast.build_features(p, seg)
    return p, seg, f, search.build_bank(p, seg, f)


def test_every_candidate_contains_phase_spread():
    for name, (_, cols) in {**search.ROUND_1, **search.ROUND_2}.items():
        assert any("Sw" in c for c in cols), name
    assert search.WINNER in search.ROUND_1


def test_holdout_disjoint_from_development():
    path = Path(__file__).resolve().parents[1] / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not set(mod.HOLDOUT) & set(mod.TICKERS)


def test_bank_is_causal(small):
    p, seg, f, bank = small
    t0 = 1000
    rng = np.random.default_rng(4)
    T, K = p.shape
    walk = np.zeros((T, K))
    walk[t0 + 1 :] = np.cumsum(rng.normal(0, 0.01, (T - t0 - 1, K)), axis=0)
    q = data.Panel(p.dates, p.tickers, **{n: getattr(p, n) * np.exp(walk) for n in data.FIELDS})
    seg_q = data.segment_panel(q, {})
    g = forecast.build_features(q, seg_q)
    bank_q = search.build_bank(q, seg_q, g)
    for k, v in bank.cols.items():
        assert np.allclose(v[: t0 + 1], bank_q.cols[k][: t0 + 1], equal_nan=True), k


def test_phase_spread_energy_equals_alpha_energy(small):
    _, _, _, bank = small
    e = np.abs(bank.S) ** 2
    from market_fatigue.spread import cs_alpha, cs_moments
    p, seg, _, _ = small
    b, g = cs_moments(p.high, p.low, p.close, valid=seg.pair_mask(p.shape))
    a = cs_alpha(b, g)
    m = np.isfinite(a) & (np.abs(a) < 0.05)
    assert np.allclose(e[1:][m], a[m] ** 2, rtol=1e-3)


def test_evaluate_and_confirm_rule(small):
    _, _, f, bank = small
    bts = [search.evaluate(f, bank, 0.10, H, {search.WINNER: search.ROUND_1[search.WINNER]}, burn_in=700)
           for H in (21, 42, 63)]
    ok, res = search.confirm(bts)
    assert len(res) == 3 and isinstance(ok, bool)
    for r in res:
        assert r["ci95"][0] <= r["delta_ll"] <= r["ci95"][1]
