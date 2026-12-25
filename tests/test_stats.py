import numpy as np
import pytest

from lossfatigue import stats


def test_blocks_keep_months_together():
    rows = stats.resamples(100, block=12, draws=50)
    assert rows.shape == (50, 100)
    assert ((np.diff(rows[:, :12], axis=1) % 100) == 1).all()


def test_a_ratio_of_sums_and_its_test():
    rng = np.random.default_rng(0)
    bottom = rng.uniform(50, 100, 300)
    r = stats.ratio(0.95 * bottom + rng.normal(0, 5, 300), bottom, null=1.0, sign=-1)
    assert r["estimate"] == pytest.approx(0.95, abs=0.01)
    assert r["lo90"] < r["estimate"] < r["hi90"] < 1
    assert r["p"] < 0.01


def test_an_interval_covers_the_truth_nine_times_in_ten():
    rng, hits = np.random.default_rng(1), 0
    for k in range(200):
        r = stats.summary(0, stats.ratio_draws(rng.normal(0, 1, 240), np.ones(240),
                                               stats.resamples(240, draws=400, seed=k)))
        hits += r["lo90"] <= 0 <= r["hi90"]
    assert 165 <= hits <= 195


def test_holm_by_hand():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
