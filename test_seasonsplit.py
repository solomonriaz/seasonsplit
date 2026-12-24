import numpy as np
import pytest

from benchmark import AHEAD, DAYS, PASSENGERS, holt_winters, made_up
from seasonsplit import Model, Season, lasso


@pytest.mark.parametrize("seed", range(20))
def test_the_solver_is_exact(seed):
    """At the minimum, the slope is zero for every number that is not zero, and too small to matter
    for the others. This is only true at the minimum."""
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 30)
    x = np.cumsum(rng.normal(size=(200, n)), axis=1)  # columns that look alike make it hard
    a, c = x.T @ x, x.T @ rng.normal(size=200) + 300 * rng.normal(size=n)
    price = rng.uniform(1, 500)
    z = lasso(a, c, price)
    slope = a @ z - c
    assert slope[z != 0] == pytest.approx(-price * np.sign(z[z != 0]), rel=1e-6)
    assert (np.abs(slope[z == 0]) <= price * (1 + 1e-6)).all()


def test_nothing_is_worth_it_when_bends_are_expensive():
    a, c = np.eye(3), np.array([1.0, -2.0, 0.5])
    assert (lasso(a, c, 2.0) == 0).all()
    assert lasso(a, c, 1.0) == pytest.approx([0, -1, 0])


def test_parts_without_noise_are_found():
    t = np.arange(800.0)
    trend = 5 + 0.02 * t - 0.05 * np.maximum(t - 800 * 0.9 * 10 / 26, 0)
    week = np.sin(2 * np.pi * t / 7) + 0.5 * np.cos(4 * np.pi * t / 7)
    model = Model([Season(7, 3)], bend=10).fit(t, trend + week)
    found = model.parts(t)
    assert found["trend"] == pytest.approx(trend, abs=0.05)
    assert found["season 7"] == pytest.approx(week, abs=0.01)
    assert sum(found.values()) == pytest.approx(model.forecast(t).middle)


def test_a_straight_line_has_no_turns():
    rng, t = np.random.default_rng(0), np.arange(500.0)
    model = Model(bend=0.03).fit(t, 3 + 0.1 * t + rng.normal(size=500))
    assert model.turns() == []


def test_a_turn_is_found():
    rng, t = np.random.default_rng(1), np.arange(1000.0)
    y = 0.1 * t - 0.2 * np.maximum(t - 500, 0) + rng.normal(size=1000)
    turns = Model(bend=0.3).fit(t, y).turns()
    assert sum(size for when, size in turns if 420 < when < 580) == pytest.approx(-0.2, abs=0.02)


def test_holidays_and_surprises():
    rng, t = np.random.default_rng(2), np.arange(700.0)
    feast = [100.0, 465.0, 690.0]
    y = 50 + 10 * np.isin(t, feast) + rng.normal(0, 0.5, 700)
    y[[33, 420]] += [-9, 9]
    model = Model(holidays={"feast": feast}).fit(t, y)
    assert model.surprises(6).tolist() == [33, 420]
    assert model.parts([690.0, 691.0])["holidays"] == pytest.approx([10, 0], abs=1)
    assert 100 in Model().fit(t, y).surprises(6), "without the calendar it is a surprise"


def test_strange_values_do_not_move_the_line():
    rng, t = np.random.default_rng(3), np.arange(400.0)
    y = 0.05 * t + rng.normal(0, 0.3, 400)
    clean = Model(bend=0.1).fit(t, y).forecast([450.0]).middle
    y[rng.choice(400, 20, replace=False)] += 40
    assert Model(bend=0.1).fit(t, y).forecast([450.0]).middle == pytest.approx(clean, abs=0.5)


def test_missing_days():
    t, y, _, _, _, _ = made_up(7)
    rng = np.random.default_rng(0)
    seasons = [Season(7, 3), Season(365.25, 6)]
    full = Model(seasons, bend=0.3).fit(t[:DAYS], y[:DAYS]).forecast(t[DAYS:]).middle
    y[rng.random(len(y)) < 0.3] = np.nan
    some = Model(seasons, bend=0.3).fit(t[:DAYS], y[:DAYS]).forecast(t[DAYS:]).middle
    assert np.abs(full - some).mean() < 1.5


def test_the_range_grows_with_the_distance():
    t, y, _, _, _, _ = made_up(8)
    f = Model([Season(7, 3), Season(365.25, 6)], bend=1.0).fit(t[:DAYS], y[:DAYS]).forecast(np.arange(DAYS, DAYS + 700))  # fmt: skip
    width = f.high - f.low
    assert (f.low < f.middle).all() and (f.middle < f.high).all()
    assert width[-50:].mean() > 1.5 * width[:50].mean()


def test_the_range_for_pure_noise():
    rng, t = np.random.default_rng(4), np.arange(3000.0)
    y = 10 + rng.normal(size=3000)
    f = Model(bend=0.03).fit(t[:2000], y[:2000]).forecast(t[2000:])
    assert ((f.low < y[2000:]) & (y[2000:] < f.high)).mean() == pytest.approx(0.8, abs=0.04)


def test_logarithms():
    y, t = np.array(PASSENGERS, float), np.arange(144.0)
    f = Model([Season(12, 5)], log=True).fit(t[:132], y[:132]).forecast(t[132:])
    assert np.abs(f.middle / y[132:] - 1).mean() < 0.08
    with pytest.raises(ValueError):
        Model(log=True).fit(t, y - 200)


def test_holt_winters_is_a_fair_opponent():
    """It continues a perfect pattern without an error."""
    t = np.arange(120)
    y = 10 + 0.5 * t + np.tile([3.0, -1, 0, -2], 30)
    ahead = np.arange(120, 132)
    assert holt_winters(y, 4, 12) == pytest.approx(
        10 + 0.5 * ahead + np.tile([3.0, -1, 0, -2], 3), abs=0.3
    )
    assert AHEAD == 90


@pytest.mark.parametrize("n", [11, 14, 20, 30, 40])
def test_short_series(n):
    t = np.arange(float(n))
    for seed in range(6):
        y = 5 + 0.1 * t + np.random.default_rng(seed).normal(0, 0.3, n)
        for seasons in ([], [Season(7, 3)]):
            middle = Model(seasons).fit(t, y).forecast([n]).middle[0]
            assert middle == pytest.approx(5 + 0.1 * n, abs=1.5)
