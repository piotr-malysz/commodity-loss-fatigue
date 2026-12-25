import numpy as np
import pandas as pd
import pytest

from lossfatigue import books, exits, fatigue, study


@pytest.fixture(scope="module")
def quick():
    patch = pytest.MonkeyPatch()
    patch.setattr(study, "SCRAMBLED", 3)
    patch.setattr(books, "PATHS", 1500)
    patch.setattr(exits, "RANDOM_BOOKS", 10)
    lives, draws, policies = books.lives, books.design_draws, books.policies
    patch.setattr(books, "lives", lambda r: lives(r, longest=10, count=200))
    patch.setattr(books, "design_draws", lambda r: draws(r, draws=5, count=300))
    patch.setattr(books, "policies", lambda b: policies(b, count=1000))
    yield
    patch.undo()


@pytest.fixture(scope="module")
def remembered(quick, tired):
    return study.compute(tired, None, {})


@pytest.fixture(scope="module")
def forgotten(quick, walk, remembered, tmp_path_factory):
    folder = tmp_path_factory.mktemp("results")
    study._write(remembered, folder / "research")
    return study.compute(walk.scrambled(np.random.default_rng(3)), study.frozen(folder), {})


def verdict(tables, name):
    return tables["verdicts"].set_index("hypothesis").loc[name]


def test_planted_memory_is_found(remembered):
    for name in ("H2", "H3", "H5a"):
        assert verdict(remembered, name)["verdict"] == "holds"
    assert remembered["miner"]["sum"].is_monotonic_decreasing


def test_nothing_is_found_where_nothing_was_planted(forgotten):
    for name in ("H2", "H3", "H4", "H5a", "H5b"):
        assert verdict(forgotten, name)["verdict"] != "holds"
    assert not (verdict(forgotten, "H6")["verdict"] == "holds").any()


def test_the_curve_of_one_sample_tells_the_lives_of_another(forgotten):
    x = forgotten["stress"]
    assert (x["broke_pct"] - x["curve_pct"]).abs().mean() < 6
    assert x.groupby("sessions")["broke_pct"].apply(lambda v: v.is_monotonic_increasing).all()


def test_what_the_research_sample_leaves_is_read_back(remembered, tmp_path):
    study._write(remembered, tmp_path / "research")
    known = study.frozen(tmp_path)
    c = remembered["curve"].iloc[0]
    assert isinstance(known["curve"], fatigue.Curve)
    assert known["curve"].m == pytest.approx(c["m"], rel=1e-5)
    assert len(known["cuts"]) == 2


def test_samples_side_by_side(remembered, forgotten):
    t = study.together(remembered["verdicts"], forgotten["verdicts"]).set_index("hypothesis")
    assert not {"H1", "H7"} & set(t.index)
    lo, hi = sorted((t.loc["H2", "research"], t.loc["H2", "holdout"]))
    assert lo <= t.loc["H2", "both"] <= hi


def test_power_grows_with_the_effect(remembered):
    v = remembered["verdicts"]
    p = study.power(v, 1000).set_index("hypothesis")
    assert p.loc["H2", "chance_holdout"] > 0.9
    weak = v.assign(estimate=np.where(v["hypothesis"] == "H2", 0.999, v["estimate"]))
    assert study.power(weak, 1000).set_index("hypothesis").loc["H2", "chance_holdout"] < p.loc["H2", "chance_holdout"]


@pytest.mark.parametrize(("next_close", "lot", "result"), [(1.0, 9.0, "holds"), (4.0, 9.0, "does not hold"),
                                                            (1.0, 5.0, "does not hold")])
def test_the_verdict_on_the_price_of_the_exit(next_close, lot, result):
    gains = {"at the stop": 9.0, "next close": next_close}
    rows = [(book, 0.05, exit_, gain) for book in ("momentum", "carry") for exit_, gain in gains.items()]
    rows += [("drawn by lot", 0.05, "at the stop", lot)]
    t = pd.DataFrame(rows, columns=["book", "stop", "exit", "gain_pp"])
    assert set(study.exit_verdicts(t)["verdict"]) == {result}
