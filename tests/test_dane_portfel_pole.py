import numpy as np
import pandas as pd
import pytest

from zmeczenie import cli, dane, pole, portfel


@pytest.fixture(scope="module")
def panel():
    return dane.synthetic_panel(25, 600, seed=11)


def test_csv_roundtrip(tmp_path, panel):
    rows = []
    for k, t in enumerate(panel.tickers):
        for i, d in enumerate(panel.dates):
            rows.append((d.date(), panel.open[i, k], panel.high[i, k], panel.low[i, k], panel.close[i, k], 1000, t))
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "Name"])
    df = df.drop(index=5)
    f = tmp_path / "all_stocks_5yr.csv"
    df.to_csv(f, index=False)
    p = dane.load_csv(f)
    assert p.shape == panel.shape
    assert np.isnan(p.close).sum() == 1
    assert np.allclose(np.nan_to_num(p.close), np.nan_to_num(np.where(np.isnan(p.close), 0, panel.close)))


def test_segmentation_cuts_bad_print_and_event(panel):
    bad, events = dane.inject_artifacts(panel, seed=1)
    seg = dane.segment_panel(bad, events, min_length=20)
    assert len(seg.bad_prints) == 1 and len(seg.event_cuts) == 1
    name, when = seg.event_cuts[0]
    k = int(np.flatnonzero(bad.tickers == name)[0])
    t = int(bad.dates.get_loc(when))
    assert all(not (s.start < t < s.stop) for s in seg.segments if s.ticker == k)
    assert seg.pair_mask(bad.shape)[t - 1, k] == False


def test_market_crash_with_rebound_is_not_a_bad_print(panel):
    f = {n: getattr(panel, n).copy() for n in dane.FIELDS}
    t = 300
    for n in dane.FIELDS:
        f[n][t:] *= 0.8
        f[n][t + 1 :] *= 1.18
    crash = dane.Panel(panel.dates, panel.tickers, **f)
    assert dane.segment_panel(crash, {}, min_length=20).bad_prints == []


def test_invalid_candles_are_masked():
    p = dane.synthetic_panel(3, 50, seed=0)
    h = p.high.copy()
    h[10, 0] = p.low[10, 0] * 0.5
    q = dane._sanitize(dane.Panel(p.dates, p.tickers, p.open, h, p.low, p.close))
    assert np.isnan(q.high[10, 0]) and np.isfinite(q.close[10, 0])


def test_diversification_identity_is_exact(panel):
    R = portfel.complete_returns(panel.log_returns())
    d = portfel.diversification(R)
    assert d.lhs == pytest.approx(d.rhs, abs=1e-10)
    assert d.lambda_max >= d.rhs - 1e-9


def test_mp_clipping_keeps_correlation_shape():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 50)) + 0.5 * rng.standard_normal((500, 1))
    C = np.corrcoef(X, rowvar=False)
    Cc, n_sig = portfel.clip_correlation(C, 500)
    assert np.allclose(np.diag(Cc), 1) and np.allclose(Cc, Cc.T) and n_sig >= 1
    assert np.linalg.eigvalsh(Cc).min() > 0


def test_field_construction(panel):
    seg = dane.segment_panel(panel, {})
    f = pole.build_field(panel, seg, estimator="edge")
    assert f.spread.size == f.x.size == f.phi.size == len(f.dates)
    assert abs(f.x.mean()) < 1e-12 and np.isfinite(f.psi).all()
    assert np.allclose(np.abs(f.psi), np.abs(f.spread))


def test_cli_demo_smoke(tmp_path):
    rc = cli.main(["demo", "--spolki", "20", "--sesje", "500", "--boot", "20", "--gbm", "3",
                   "--surogaty", "10", "--L", "0.1", "0.2", "--out", str(tmp_path)])
    assert rc == 0
    for name in ("raport.txt", "wyniki.json", "rys1_wohler.png", "rys2_prog.png", "rys3_pole.png", "epizody_L20.csv"):
        assert (tmp_path / name).exists(), name
