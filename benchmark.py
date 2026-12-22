"""Forecasts for made-up series with known parts, and for the passengers of 1949 to 1960. Writes
results.json."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from seasonsplit import Model, Season

# Airline passengers per month in thousands, 1949 to 1960 (Box and Jenkins, 1976, series G).
PASSENGERS = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]  # fmt: skip
DAYS, AHEAD = 1096, 90
WEEK_AND_YEAR = [Season(7, 3), Season(365.25, 6)]


def made_up(seed):
    """Three years of days and what they are made of. The trend can also bend in the 90 days after
    that, which no forecast can know."""
    rng, t = np.random.default_rng(seed), np.arange(DAYS + AHEAD, dtype=float)
    slopes = rng.normal(0, 0.04, rng.integers(2, 6))
    trend = 100 + slopes[0] * t
    for slope, place in zip(slopes[1:], rng.uniform(100, DAYS + AHEAD, len(slopes))):
        trend += slope * np.maximum(t - place, 0)
    week = rng.normal(0, 4, 7)
    parts = {
        "trend": trend,
        "week": (week - week.mean())[t.astype(int) % 7],
        "year": np.zeros(len(t)),
    }
    for k in range(1, 4):
        a, b = rng.normal(0, 6 / k, 2)
        parts["year"] += a * np.sin(2 * np.pi * k * t / 365.25) + b * np.cos(
            2 * np.pi * k * t / 365.25
        )
    feast = [120.0 + 365 * k + rng.integers(-15, 15) for k in range(4)]
    parts["holidays"] = 20.0 * np.isin(t, feast)
    truth = sum(parts.values())
    strange = rng.random(len(t)) < 0.01
    values = truth + rng.normal(0, 2, len(t)) + strange * rng.choice([-30, 30], len(t))
    return t, values, parts, truth, {"feast": feast}, strange


def holt_winters(y, period, ahead):
    """Level, trend and season that follow the values step by step (Winters, 1960). Of 1,000 settings
    it takes the one that was best at predicting the next value."""
    grid = np.array(list(product([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.95], [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9])))  # fmt: skip
    a, b, g = grid.T
    first, second = y[:period].mean(), y[period : 2 * period].mean()
    level, trend = np.full(len(grid), first), np.full(len(grid), (second - first) / period)
    season, error = np.tile(y[:period] - first, (len(grid), 1)), np.zeros(len(grid))
    for i in range(period, len(y)):
        s = season[:, i % period]
        error += (y[i] - level - trend - s) ** 2
        new = a * (y[i] - s) + (1 - a) * (level + trend)
        trend = b * (new - level) + (1 - b) * trend
        season[:, i % period] = g * (y[i] - new) + (1 - g) * s
        level = new
    k = error.argmin()
    steps = np.arange(1, ahead + 1)
    return level[k] + steps * trend[k] + season[k, (len(y) + steps - 1) % period]


def repeat(y, period, ahead):
    """The same as in the last period."""
    return y[len(y) - period + np.arange(ahead) % period]


def off(forecast, real):
    return float(np.abs(forecast - real).mean())


def inside(f, real):
    return float(((f.low <= real) & (real <= f.high)).mean())


def one(seed):
    t, y, parts, truth, holidays, strange = made_up(seed)
    old, new = slice(0, DAYS), slice(DAYS, None)
    begin = time.perf_counter()
    model = Model(WEEK_AND_YEAR, holidays).fit(t[old], y[old])
    seconds = time.perf_counter() - begin
    f, model.trials = model.forecast(t[new]), []
    plain = model.forecast(t[new])
    real = truth[new] + (y - truth)[new] * ~strange[new]
    found = model.parts(t[old])
    hits = np.isin(t[old], model.surprises())
    return {
        "seasonsplit": off(f.middle, real),
        "Holt-Winters, week": off(holt_winters(y[old], 7, AHEAD), real),
        "same as last week": off(repeat(y[old], 7, AHEAD), real),
        "same as last year": off(y[DAYS - 364 : DAYS - 364 + AHEAD], real),
        "the truth itself": off(truth[new], real),
        "inside": inside(f, real),
        "inside, not stretched": inside(plain, real),
        "trend error": off(found["trend"], parts["trend"][old]),
        "week error": off(found["season 7"], parts["week"][old]),
        "year error": off(found["season 365.25"], parts["year"][old]),
        "surprises found": float(hits[strange[old]].mean()),
        "false surprises": float(hits[~strange[old]].mean()),
        "bend": model.bend,
        "seconds": seconds,
    }


def walk(seed):
    """A series without any parts: every day is the day before plus chance."""
    rng, t = np.random.default_rng(seed), np.arange(DAYS + AHEAD, dtype=float)
    y = 100 + np.cumsum(rng.normal(0, 1, len(t)))
    model, real = Model(WEEK_AND_YEAR).fit(t[:DAYS], y[:DAYS]), y[DAYS:]
    f, model.trials = model.forecast(t[DAYS:]), []
    plain = model.forecast(t[DAYS:])
    return {"seasonsplit": off(f.middle, real), "same as yesterday": off(y[DAYS - 1], real), "inside": inside(f, real), "inside, not stretched": inside(plain, real)}  # fmt: skip


def passengers(year):
    """One year ahead. All methods see the logarithm, because the pattern grows with the trend."""
    y, cut = np.array(PASSENGERS, float), 12 * (year - 1949)
    t, real, logs = np.arange(len(y), dtype=float), y[cut : cut + 12], np.log(y[:cut])
    model = Model([Season(12, 5)], log=True).fit(t[:cut], y[:cut])
    f, model.trials = model.forecast(t[cut : cut + 12]), []
    plain = model.forecast(t[cut : cut + 12])
    ways = {
        "seasonsplit": f.middle,
        "Holt-Winters": np.exp(holt_winters(logs, 12, 12)),
        "same as last year": y[cut - 12 : cut],
    }
    row = {k: round(100 * float(np.abs(v / real - 1).mean()), 1) for k, v in ways.items()}
    return {
        "year": year,
        **row,
        "inside": round(12 * inside(f, real)),
        "inside, not stretched": round(12 * inside(plain, real)),
    }


def mean(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}


if __name__ == "__main__":
    assert sum(PASSENGERS) == 40363 and len(PASSENGERS) == 144
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one, range(100, 160)))
        # These were not used while I worked on the program, and were run once at the end.
        new = list(pool.map(one, range(1000, 1060)))
        results = {
            "made up, 60 series": mean(rows),
            "made up, 60 new series": mean(new),
            "better than Holt-Winters": sum(
                r["seasonsplit"] < r["Holt-Winters, week"] for r in rows
            ),
            "better than Holt-Winters, new": sum(
                r["seasonsplit"] < r["Holt-Winters, week"] for r in new
            ),
            "random walks, 60 series": mean(list(pool.map(walk, range(60)))),
            "random walks, 60 new series": mean(list(pool.map(walk, range(1000, 1060)))),
            "passengers, error in %": list(pool.map(passengers, range(1953, 1961))),
        }
    years = results["passengers, error in %"]
    results["passengers, mean"] = {
        k: round(float(np.mean([y[k] for y in years])), 2) for k in years[0] if k != "year"
    }
    for name, value in results.items():
        print(name, *(value if isinstance(value, list) else [value]), sep="\n   ")
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
