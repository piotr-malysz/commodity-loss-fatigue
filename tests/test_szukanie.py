import importlib.util
from pathlib import Path

import numpy as np
import pytest

from zmeczenie import dane, prognoza, szukanie


@pytest.fixture(scope="module")
def small():
    p = dane.synthetic_panel(20, 1400, seed=9, spread_median=0.01)
    seg = dane.segment_panel(p, {})
    f = prognoza.build_features(p, seg)
    return p, seg, f, szukanie.build_bank(p, seg, f)


def test_every_candidate_contains_phase_spread():
    for name, (_, cols) in {**szukanie.ROUND_1, **szukanie.ROUND_2}.items():
        assert any("Sw" in c for c in cols), name
    assert szukanie.WINNER in szukanie.ROUND_1


def test_holdout_disjoint_from_development():
    path = Path(__file__).resolve().parents[1] / "pobierz_dane.py"
    spec = importlib.util.spec_from_file_location("pobierz_dane", path)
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
    q = dane.Panel(p.dates, p.tickers, **{n: getattr(p, n) * np.exp(walk) for n in dane.FIELDS})
    seg_q = dane.segment_panel(q, {})
    g = prognoza.build_features(q, seg_q)
    bank_q = szukanie.build_bank(q, seg_q, g)
    for k, v in bank.cols.items():
        assert np.allclose(v[: t0 + 1], bank_q.cols[k][: t0 + 1], equal_nan=True), k


def test_phase_spread_energy_equals_alpha_energy(small):
    _, _, _, bank = small
    e = np.abs(bank.S) ** 2
    from zmeczenie.spread import cs_alpha, cs_moments
    p, seg, _, _ = small
    b, g = cs_moments(p.high, p.low, p.close, valid=seg.pair_mask(p.shape))
    a = cs_alpha(b, g)
    m = np.isfinite(a) & (np.abs(a) < 0.05)
    assert np.allclose(e[1:][m], a[m] ** 2, rtol=1e-3)


def test_evaluate_and_confirm_rule(small):
    _, _, f, bank = small
    bts = [szukanie.evaluate(f, bank, 0.10, H, {szukanie.WINNER: szukanie.ROUND_1[szukanie.WINNER]}, burn_in=700)
           for H in (21, 42, 63)]
    ok, res = szukanie.confirm(bts)
    assert len(res) == 3 and isinstance(ok, bool)
    for r in res:
        assert r["ci95"][0] <= r["delta_ll"] <= r["ci95"][1]
