"""Splits a time series into trend, seasons and surprises, and forecasts it.

Visitors per day, sales per month, electricity per hour: many series are a sum of simple parts. There
is a line that bends now and then, a pattern that comes back every week and one that comes back every
year, a few holidays, and noise. This program finds the parts. A forecast then only has to continue
each of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np


class Season(NamedTuple):
    period: float  # 7 for a week, if the times are days
    waves: int  # how detailed the pattern can be


class Forecast(NamedTuple):
    middle: np.ndarray
    low: np.ndarray
    high: np.ndarray


def lasso(a: np.ndarray, c: np.ndarray, price: float) -> np.ndarray:
    """The exact minimum of x·a·x / 2 - c·x + price · Σ|x|. If you know which numbers are not zero, and
    their signs, the rest is a linear equation. This finds the signs step by step (feature-sign search,
    Lee, Battle, Raina and Ng, 2006)."""
    x, small = np.zeros(len(c)), 1e-9 * max(price, np.abs(c).max(initial=0), 1e-300)

    def cost(z: np.ndarray) -> float:
        return z @ a @ z / 2 - c @ z + price * np.abs(z).sum()

    for _ in range(100 * len(c) + 100):
        slope, sign = a @ x - c, np.sign(x)
        if np.abs(slope + price * sign)[sign != 0].max(initial=0) <= small:
            wish = np.where(sign == 0, np.abs(slope) - price, 0)  # who gains by not being zero?
            j = wish.argmax() if len(c) else 0
            if not len(c) or wish[j] <= small:
                return x
            sign[j] = -np.sign(slope[j])
        on = np.flatnonzero(sign)
        goal = np.zeros(len(c))
        goal[on] = np.linalg.solve(a[np.ix_(on, on)], c[on] - price * sign[on])
        # On the way there, some numbers may pass zero. Stop at the best of these places.
        places = [goal]
        for k in on[x[on] * goal[on] < 0]:
            place = x + (goal - x) * x[k] / (x[k] - goal[k])
            place[k] = 0
            places.append(place)
        x = min(places, key=cost)
    raise ArithmeticError("no solution found")


class Model:
    """`bend` says how easily the trend may change its direction. Without it, the model tries several
    values, forecasts parts of the past with each, and takes the best one."""

    def __init__(self, seasons: Sequence[Season] = (), holidays: Mapping[str, Sequence[float]] | None = None, log: bool = False, bend: float | None = None, places: int = 25) -> None:  # fmt: skip
        self.seasons, self.holidays, self.log = list(seasons), dict(holidays or {}), log
        self.bend, self.places = bend, places

    def _columns(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The smooth part [1, time, waves, holidays] and the places where the trend can bend."""
        t = (times - self.start) / self.span
        smooth = [np.ones_like(t), t]
        for period, waves in self.seasons:
            for k in range(1, waves + 1):
                angle = 2 * np.pi * k * times / period
                smooth += [np.sin(angle), np.cos(angle)]
        smooth += [np.isin(times, list(days)).astype(float) for days in self.holidays.values()]
        return np.stack(smooth, axis=1), np.maximum(t[:, None] - self.corners, 0)

    def fit(self, times: Sequence[float], values: Sequence[float]) -> Model:
        times, values = np.asarray(times, float), np.asarray(values, float)
        known = np.isfinite(values)
        times, values = times[known], values[known]
        if self.log and (values <= 0).any():
            raise ValueError("log needs values above zero")
        if len(times) < 10:
            raise ValueError("too few values")
        self.trials = []
        if self.bend is None:
            self._practise(times, values)
        self.start, self.span = times.min(), np.ptp(times)
        self.corners = 0.9 * np.arange(1, self.places + 1) / (self.places + 1)
        y = np.log(values) if self.log else values
        self.shift, self.scale = np.median(y), np.std(y) or 1.0
        y = (y - self.shift) / self.scale
        smooth, hinges = self._columns(times)
        weight, noise, rest = np.ones(len(y)), 0.3, np.zeros(len(y))
        for _ in range(100):
            # Trend and level are free. Waves and holidays get a weak pull towards zero, for the case
            # that there is too little data to know them.
            calm = np.full(smooth.shape[1], 0.01 * noise**2)
            calm[:2] = 1e-9
            left = smooth.T * weight
            inner = np.linalg.inv(left @ smooth + np.diag(calm))
            mixed = left @ hinges
            a = (hinges.T * weight) @ hinges - mixed.T @ inner @ mixed
            c = (hinges.T * weight) @ y - mixed.T @ inner @ (left @ y)
            # With few values, several places to bend mean the same. This makes the answer unique.
            a += 1e-10 * np.trace(a) * np.eye(len(a))
            self.bends = lasso(a, c, noise**2 / self.bend)
            self.waves = inner @ (left @ y - mixed @ self.bends)
            before, rest = rest, y - smooth @ self.waves - hinges @ self.bends
            noise = max(1.4826 * np.median(np.abs(rest)), 1e-6)
            # Whatever is far away from the line pulls less (Huber, 1964).
            weight = np.minimum(1, 2.5 * noise / np.maximum(np.abs(rest), 1e-12))
            if np.abs(rest - before).max() < 0.01 * noise:
                break
        self.rest, self.noise, self.times = rest, noise, times
        return self

    def _practise(self, times: np.ndarray, values: np.ndarray) -> None:
        """Forecasts each of the last four tenths of the past from what was known before it."""
        step, best = 0.1 * np.ptp(times), np.inf
        for bend in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            trials, error = [], 0.0
            for cut in times.max() - step * np.arange(4, 0, -1):
                old, new = times <= cut, (times > cut) & (times <= cut + step)
                if old.sum() < 10 or not new.any():
                    continue
                model = Model(self.seasons, self.holidays, self.log, bend, self.places)
                model.fit(times[old], values[old])
                real = np.log(values[new]) if self.log else values[new]
                error += np.abs(real - model._middle(times[new])).mean()
                trials.append((model, times[new], real))
            if error < best:
                best, self.bend, self.trials = error, bend, trials

    def _stretch(self, share: float) -> float:
        """How much wider the ranges would have had to be to enclose `share` of the values in these
        four tests. Without this they are too narrow, because the model may be wrong."""
        needed = [1.0]
        for model, times, real in self.trials:
            middle, low, high = model._range(times, share, 300, 0)
            needed.extend(
                np.where(
                    real > middle,
                    (real - middle) / (high - middle),
                    (middle - real) / (middle - low),
                )
            )
        return max(1.0, float(np.quantile(needed, share)))

    def _middle(self, times: np.ndarray) -> np.ndarray:
        smooth, hinges = self._columns(times)
        return self.shift + self.scale * (smooth @ self.waves + hinges @ self.bends)

    def parts(self, times: Sequence[float]) -> dict[str, np.ndarray]:
        """Trend, every season and all holidays. Their sum is the model (its logarithm with `log`)."""
        times = np.asarray(times, float)
        smooth, hinges = self._columns(times)
        found = {
            "trend": self.shift
            + self.scale * (smooth[:, :2] @ self.waves[:2] + hinges @ self.bends)
        }
        at = 2
        for period, waves in self.seasons:
            found[f"season {period:g}"] = self.scale * (smooth[:, at : at + 2 * waves] @ self.waves[at : at + 2 * waves])  # fmt: skip
            at += 2 * waves
        found["holidays"] = self.scale * (smooth[:, at:] @ self.waves[at:])
        return found

    def turns(self) -> list[tuple[float, float]]:
        """When the trend changed, and by how much per unit of time."""
        size = self.scale * self.bends / self.span
        return [(self.start + c * self.span, s) for c, s in zip(self.corners, size) if s]

    def surprises(self, limit: float = 4.0) -> np.ndarray:
        """The times whose values are further away from the model than `limit` times the noise."""
        return self.times[np.abs(self.rest) > limit * self.noise]

    def forecast(self, times: Sequence[float], share: float = 0.8, tries: int = 1000, seed: int = 0) -> Forecast:  # fmt: skip
        """`low` and `high` should enclose `share` of the real values."""
        middle, low, high = self._range(np.asarray(times, float), share, tries, seed)
        wider = self._stretch(share)
        low, high = middle - wider * (middle - low), middle + wider * (high - middle)
        return Forecast(*(np.exp(x) if self.log else x for x in (middle, low, high)))

    def _range(
        self, times: np.ndarray, share: float, tries: int, seed: int
    ) -> tuple[np.ndarray, ...]:
        """Looks at many possible futures, in which the trend bends as often and as much as it did in
        the past, with noise that is drawn from the noise of the past (Taylor and Letham, 2018)."""
        rng = np.random.default_rng(seed)
        t = (times - self.start) / self.span
        step = self.corners[0]
        corners = 1 + step * np.arange(max(int(np.ceil((t.max() - 1) / step)), 0))
        size = np.abs(self.bends).mean()
        bends = rng.laplace(0, max(size, 1e-12), (tries, len(corners)))
        futures = bends @ np.maximum(t - corners[:, None], 0) + rng.choice(
            self.rest, (tries, len(t))
        )
        middle = self._middle(times)
        spread = self.scale * np.quantile(futures, [(1 - share) / 2, (1 + share) / 2], axis=0)
        return middle, middle + np.minimum(spread[0], -1e-12), middle + np.maximum(spread[1], 1e-12)
