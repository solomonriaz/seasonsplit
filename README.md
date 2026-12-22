# seasonsplit

[![tests](https://github.com/solomonriaz/seasonsplit/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/seasonsplit/actions/workflows/tests.yml)

Splits a time series into trend, seasons, holidays and surprises, and uses the parts to forecast it. On 60 made-up series that I had not used before, its forecast for the next 90 days was off by 1.9 on average. Someone who knows the exact formula behind the series would be off by 1.6, because of the noise. On a famous real series, a simpler method from 1960 is better.

```python
import numpy as np

from seasonsplit import Model, Season

days, rng = np.arange(730.0), np.random.default_rng(0)
visitors = 200 + 0.1 * days - 0.3 * np.maximum(days - 400, 0)  # the trend turns on day 400
visitors += 30 * np.sin(2 * np.pi * days / 7) + rng.normal(0, 5, 730)
visitors[100] = 900  # somebody famous posted a link

model = Model([Season(period=7, waves=3)]).fit(days, visitors)
print("strange days", model.surprises())
day, change = max(model.turns(), key=lambda turn: abs(turn[1]))
print(f"largest turn on day {day:.0f}")
ahead = model.forecast(np.arange(730.0, 760.0))
print(f"day 759: {ahead.middle[-1]:.0f}, between {ahead.low[-1]:.0f} and {ahead.high[-1]:.0f}")
```

```
strange days [100.]
largest turn on day 404
day 759: 182, between 175 and 188
```

## Inspired by Meta

[Prophet](https://github.com/facebook/prophet) is a forecasting tool from Facebook. It treats a series as a sum of parts that a person can look at and understand: a trend that bends, patterns that repeat, and holidays. [The paper](https://doi.org/10.1080/00031305.2017.1380080) (Taylor and Letham, 2018) is about people who know their business and are no experts in statistics. I liked that thought and built the idea with numpy alone.

This is an independent project. It is not affiliated with Meta and contains no code of Prophet. I have not compared the two.

## How it works

- **Trend.** A line that may bend at 25 places. Every bend has a price, so most of them stay close to zero. The best bends are found exactly, with the feature-sign search of [Lee, Battle, Raina and Ng](https://doi.org/10.7551/mitpress/7503.003.0105).
- **Seasons.** A sum of a few waves for each. Three waves are enough for a week.
- **Surprises.** Values far away from the line pull less on it (Huber, 1964), so one strange day does not bend everything. Afterwards they are easy to spot.
- **How much may the trend bend?** The model goes back in time, forecasts each of the last four tenths of the series from what was known before, and takes the setting that did best.
- **How sure is it?** It imagines 1,000 futures in which the trend keeps bending as it did in the past. If the ranges were too narrow in the four tests, they are made wider.

## Results

From `results.json`, written by `python benchmark.py`. Three years of made-up days with a trend, a week, a year, holidays, noise and strange days. The task is to forecast the next 90 days. The numbers are average errors.

|  | 60 series | 60 new series |
| --- | --- | --- |
| this program | 2.0 | 1.9 |
| Holt-Winters with a weekly pattern | 9.4 | 8.9 |
| the same as last week | 8.1 | 5.7 |
| the same as last year | 18.8 | 18.9 |
| someone who knows the formula | 1.6 | 1.6 |

I worked on the program with the first 60 series and ran the new ones once at the end. The comparison is a little unfair, because the series are built from the same kinds of parts that the model looks for. The simple methods know nothing about the year, the holidays or the strange days.

The ranges are meant to hold 80% of the values. They held 78.7% and 81.1%. Before I added the part that makes them wider, it was 71.9% and 74.8%.

## Where it fails

**Airline passengers, 1949 to 1960** (Box and Jenkins, 1976), one year ahead, average error in percent. The simple method of [Winters (1960)](https://doi.org/10.1287/mnsc.6.3.324) wins in 6 of 8 years.

| Year | This program | Holt-Winters | Same as last year | Months inside the range |
| --- | --- | --- | --- | --- |
| 1953 | 5.1 | 4.9 | 12.1 | 7 of 12 |
| 1954 | 10.4 | 4.8 | 6.8 | 2 of 12 |
| 1955 | 5.1 | 7.2 | 15.8 | 11 of 12 |
| 1956 | 5.1 | 3.2 | 13.5 | 11 of 12 |
| 1957 | 3.3 | 4.0 | 10.8 | 11 of 12 |
| 1958 | 12.0 | 9.4 | 3.1 | 1 of 12 |
| 1959 | 8.8 | 3.6 | 11.1 | 11 of 12 |
| 1960 | 3.4 | 3.3 | 10.0 | 11 of 12 |
| average | 6.65 | 5.05 | 10.4 | 8.1 of 12 |

In 1954 and 1958 the growth slowed down. A trend that is made of long lines notices that late, and the range is far too sure of itself.

**Series without any parts.** If every day is just the day before plus chance, the best forecast is today's value. It is off by 4.7, and this program by 8.6, because it sees trends that are not there.

## Run it

```
git clone https://github.com/solomonriaz/seasonsplit
cd seasonsplit
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- You have to say which seasons and holidays there are.
- It has to see the whole series again for every new forecast. For three years of days that takes about 60 ms.
- It knows nothing about causes. If a price changes tomorrow, it cannot know.

## License

MIT, for the code in this repository.
