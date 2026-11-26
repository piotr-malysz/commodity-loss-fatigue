import hashlib

import numpy as np
import pandas as pd

from zmeczenie import dane
from zmeczenie import potwierdzenie_fazy as pf
from zmeczenie.prognoza import Backtest


def _panel_with_problems():
    p = dane.synthetic_panel(12, 400, seed=3)
    f = {n: getattr(p, n).copy() for n in dane.FIELDS}
    rng = np.random.default_rng(0)
    f["close"][rng.choice(400, 12, replace=False), 0] = np.nan
    rows = rng.choice(400, 40, replace=False)
    f["high"][rows, 1] = f["low"][rows, 1] = f["close"][rows, 1] = f["open"][rows, 1]
    f["close"][:150, 2] = np.nan
    for n in dane.FIELDS:
        f[n][:150, 2] = np.nan
    stray = pd.Timestamp(p.dates[200]) + pd.Timedelta(hours=12)
    dates = p.dates.insert(201, stray)
    g = {n: np.insert(f[n], 201, np.nan, axis=0) for n in dane.FIELDS}
    for n in dane.FIELDS:
        g[n][201, 3] = f[n][200, 3]
    return dane.Panel(dates, p.tickers, **g)


def test_sessions_skip_stray_rows():
    p = _panel_with_problems()
    s = pf.sessions(p)
    assert s.sum() == 400 and not s[201]


def test_screen_rules_a_and_b():
    p = _panel_with_problems()
    w, tab = pf.screen(p, str(p.dates[0].date()), str(p.dates[-1].date()))
    assert w.shape == (400, 12)
    t = tab.set_index("ticker")
    names = p.tickers
    assert not t.loc[names[0], "regula_a"] and t.loc[names[0], "powod"].startswith("a)")
    assert t.loc[names[1], "regula_a"] and not t.loc[names[1], "regula_b"]
    assert not t.loc[names[2], "przechodzi"]
    assert t.loc[list(names[3:]), "przechodzi"].all()
    _, tab2 = pf.screen(p, str(p.dates[150].date()), str(p.dates[-1].date()))
    assert tab2.set_index("ticker").loc[names[2], "przechodzi"]


def _backtest(seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    days, k = 300, 20
    origin = np.repeat(np.arange(days) * 5, k)
    stock = np.tile(np.arange(k), days)
    q = 1 / (1 + np.exp(-rng.normal(-2, 1, origin.size)))
    y = (rng.random(origin.size) < q).astype(float)
    good = np.clip(q + shift * (y - q), 1e-4, 1 - 1e-4)
    noisy = np.clip(q * np.exp(rng.normal(0, 0.3, q.size)), 1e-4, 1 - 1e-4)
    dates = pd.bdate_range("2010-01-01", periods=days * 5)[origin]
    return Backtest(L=0.1, H=21, dates=dates, y=y, p={"klimatologia": np.full(y.size, y.mean()), "A": good, "B": noisy},
                    origin=origin, step=5, stock=stock)


def test_masked_gain_matches_compare_and_verdict():
    bt = _backtest(shift=0.2)
    c = pf.masked_gain(bt, "A", "B")
    ref = bt.compare("A", "B")
    assert np.isclose(c["delta_ll"], ref["delta_ll"]) and np.allclose(c["ci95"], ref["ci95"])
    assert np.isclose(c["rel_gain"], ref["rel_gain"])
    assert pf.verdict(c) == "POTWIERDZONY" and pf.verdict(pf.masked_gain(bt, "B", "A")) == "SZKODZI"
    flat = dict(ci95=(-0.01, 0.02))
    assert pf.verdict(flat) == "NIEPOTWIERDZONY"
    half = bt.stock < 10
    assert pf.masked_gain(bt, "A", "B", half)["n"] == int(half.sum())


def test_by_year_and_by_stock():
    bt = _backtest(shift=0.2)
    yr = pf.by_year(bt, "A", "B")
    assert (yr["zysk"] > 0).all() and yr["n"].sum() == bt.y.size
    st = pf.by_stock(bt, np.array([f"T{i}" for i in range(20)]), "A", "B")
    assert st.size == 20 and (st > 0).mean() > 0.8


def test_registered_hashes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    h = hashlib.sha256(b"x = 1\n").hexdigest()
    reg = tmp_path / "rej.txt"
    reg.write_text(f"9. KOD\n   {h}  a.py\n   {'0' * 64}  b.py\n", encoding="utf-8")
    assert pf.registered_hashes(reg) == {"a.py": h, "b.py": "0" * 64}
    assert pf.check_hashes(tmp_path, "rej.txt") == {"a.py": True, "b.py": False}


def test_check_hashes_accepts_same_syntax_tree(tmp_path):
    (tmp_path / "a.py").write_text("x = 1  # uwaga\n\n\ny = 2\n")
    reg = tmp_path / "rej.txt"
    reg.write_text(f"   {hashlib.sha256((tmp_path / 'a.py').read_bytes()).hexdigest()}  a.py\n", encoding="utf-8")
    (tmp_path / "ast.txt").write_text(f"   {pf.ast_hash(tmp_path / 'a.py')}  a.py\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    assert pf.check_hashes(tmp_path, "rej.txt", "brak.txt") == {"a.py": False}
    assert pf.check_hashes(tmp_path, "rej.txt", "ast.txt") == {"a.py": True}
    (tmp_path / "a.py").write_text("x = 1\ny = 3\n")
    assert pf.check_hashes(tmp_path, "rej.txt", "ast.txt") == {"a.py": False}


def test_ast_hash_ignores_docstrings_only(tmp_path):
    a, b, c = tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"
    a.write_text('"""Moduł."""\n\n\ndef f(x):\n    """Opis."""\n    return x + 1\n\n\nclass K:\n    """K."""\n\n    y = "napis"\n')
    b.write_text('def f(x):\n    return x + 1\n\n\nclass K:\n    y = "napis"\n')
    c.write_text('def f(x):\n    return x + 1\n\n\nclass K:\n    y = "inny"\n')
    assert pf.ast_hash(a) == pf.ast_hash(b) != pf.ast_hash(c)


def test_project_code_matches_registration():
    assert all(pf.check_hashes().values())


def test_registration_matches_constants():
    txt = open(pf.REGISTRATION, encoding="utf-8").read()
    assert f"„{pf.VARIANT}”" in txt and f"„{pf.AGAINST}”" in txt
    assert "L = 10%, H = 21" in txt and f"{pf.MAIN_WINDOW[0]} – {pf.MAIN_WINDOW[1]}" in txt
    assert f"{pf.OOT_WINDOW[0]} – {pf.OOT_WINDOW[1]}" in txt and pf.FIRST_QUOTE_BY in txt
    assert "99%" in txt and "5%" in txt


def test_format_side_marks_significance():
    def c(g, lo, hi):
        return dict(rel_gain=g, ci_rel=(lo, hi))
    side = {"zadania": {"21": {"calosc": c(0.005, 0.001, 0.009), "do_2000": c(0.006, 0.002, 0.01), "od_2001": c(0.002, -0.002, 0.008),
                               "lata": {}}},
            "faza_mediana": {1990: 0.7, 2004: 0.13}}
    lines = pf.format_side(side)
    row = next(line for line in lines if line.strip().startswith("2001–2004"))
    assert "+0.20% " in row and "*" not in row
    assert "+0.50%*" in next(line for line in lines if line.strip().startswith("1990–2004"))
    assert "+0.70° (1990)" in " ".join(lines)
