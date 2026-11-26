import pandas as pd

from zmeczenie import cli, dane


def test_cli_wohler_smoke(tmp_path):
    p = dane.synthetic_panel(20, 500, seed=3)
    rows = [pd.DataFrame({"date": p.dates, "Name": t, "open": p.open[:, k], "high": p.high[:, k],
                          "low": p.low[:, k], "close": p.close[:, k]}) for k, t in enumerate(p.tickers)]
    csv = tmp_path / "panel.csv"
    pd.concat(rows).to_csv(csv, index=False)
    rc = cli.main(["wohler", "--csv", str(csv), "--boot", "20", "--gbm", "3", "--L", "0.1", "0.2",
                   "--out", str(tmp_path / "out")])
    assert rc == 0
    for name in ("raport.txt", "wyniki.json", "rys1_wohler.png", "rys2_prog.png", "epizody_L20.csv"):
        assert (tmp_path / "out" / name).exists(), name
