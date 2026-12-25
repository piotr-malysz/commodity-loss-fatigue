import numpy as np
import pytest

from lossfatigue import now
from lossfatigue.fatigue import Curve


def test_the_most_stressed_market_comes_first_and_lives_shortest(walk):
    curve = Curve(1.0, 1.6, 0.9)
    t = now.table(walk, 0.10, curve)
    assert len(t) == len(walk.markets)
    assert t["stress"].is_monotonic_decreasing
    assert t["median life, sessions"].is_monotonic_increasing
    assert (t["in a quarter, %"] > t["broken in a month, %"]).all()
    top = t.iloc[0]
    assert top["volatility, % a year"] == pytest.approx(100 * np.sqrt(252) * top["stress"] * -np.log(0.9))
    assert curve.chance(top["median life, sessions"], top["stress"]) == pytest.approx(0.5)


def test_a_wider_limit_gives_a_longer_life(walk):
    curve = Curve(1.0, 1.6, 0.9)
    narrow, wide = (now.table(walk, limit, curve)["median life, sessions"].median() for limit in (0.05, 0.20))
    assert wide > 5 * narrow
