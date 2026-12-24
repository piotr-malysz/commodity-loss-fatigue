import numpy as np
import pytest
from conftest import market_panel

from lossfatigue import exits


def test_the_price_of_the_exit_by_hand():
    p = market_panel(0.01 * np.where(np.arange(560) % 2, 1.0, -1.0)[:, None])
    a = p.ends[0]
    p.r[p.first:, 0] = 0.0
    p.r[a + 2:a + 6, 0] = [0.10, -0.04, -0.04, 0.05]
    plain, stopped = exits.positions(p)
    path = np.cumprod([1.10, 0.96, 0.96, 1.05])
    assert plain[0, 0, 0] == pytest.approx(path[-1] - 1)
    at_stop, same, later = stopped[0, 0, 0, 0]
    assert at_stop == pytest.approx(1.10 * 0.95 - 1)            # 5% below the best close
    assert same == pytest.approx(path[2] - 1)
    assert later == pytest.approx(path[3] - 1)
    assert np.allclose(stopped[0, 0, 0, 2], plain[0, 0, 0])     # 20% was never lost


def test_a_stop_earns_only_by_its_price(walk):
    t = exits.table(walk.without_drift()).set_index(["book", "stop", "exit"])
    for name in ("momentum", "carry", "drawn by lot"):
        free, honest = (t.loc[(name, 0.05, x), "gain_pp"] for x in ("at the stop", "next close"))
        assert free > 4
        assert abs(honest) < 0.35 * free
    assert t.loc[("momentum", 0.05, "next close"), "net_gain_pp"] < t.loc[("momentum", 0.05, "next close"), "gain_pp"]
