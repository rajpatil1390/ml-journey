"""Turn a time series into model inputs.

Models such as SVR only see a table of numbers (a feature matrix), not "time". So we describe
each day with columns a model can learn from:

- lags: the value 1, 2, ... days earlier ("yesterday's demand is a good guess for today"),
- calendar columns: day of the week (Sunday is quieter) and the time of year,
- Fourier terms: smooth sine and cosine waves with a one-year period, a compact way to say
  "summer is high, winter is low" with a handful of numbers.
"""

import numpy as np
import pandas as pd

YEAR = 365.25
DEFAULT_LAGS = (1, 2, 3, 7, 14)


def sliding_window(values, timesteps: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut a 1-D series into overlapping windows of ``timesteps`` values.

    The first ``timesteps - 1`` values of each window are the inputs and the last one is the
    target, as in lesson 3 (SVR): with timesteps=5, four past hours predict the fifth.
    """
    values = np.asarray(values, dtype=float).ravel()
    windows = np.lib.stride_tricks.sliding_window_view(values, timesteps)
    return windows[:, :-1], windows[:, -1]


def fourier_terms(index: pd.DatetimeIndex, k: int = 4, period: float = YEAR) -> pd.DataFrame:
    """``k`` pairs of sine/cosine waves with the given period (in days).

    Pair j completes j cycles a year: j=1 is the slow summer/winter swing, higher j add
    sharper bumps such as the monsoon. Day 1 of every year gets the same values.
    """
    position = (index.dayofyear.to_numpy() - 1) / period
    columns = {}
    for j in range(1, k + 1):
        columns[f"sin_{j}"] = np.sin(2 * np.pi * j * position)
        columns[f"cos_{j}"] = np.cos(2 * np.pi * j * position)
    return pd.DataFrame(columns, index=index)


def day_of_week_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    """One 0/1 column per weekday, Tuesday to Sunday. Monday is the baseline (all zeros)."""
    names = ["tue", "wed", "thu", "fri", "sat", "sun"]
    dow = index.dayofweek.to_numpy()
    return pd.DataFrame({name: (dow == d + 1).astype(float) for d, name in enumerate(names)},
                        index=index)


def calendar_features(index: pd.DatetimeIndex, start: pd.Timestamp, k: int = 4) -> pd.DataFrame:
    """Trend (years since ``start``), yearly Fourier terms and weekday dummies."""
    trend = pd.DataFrame({"trend": (index - start).days.to_numpy() / YEAR}, index=index)
    return pd.concat([trend, fourier_terms(index, k), day_of_week_dummies(index)], axis=1)


def lag_features(history: pd.Series, dates: pd.DatetimeIndex,
                 lags: tuple[int, ...] = DEFAULT_LAGS) -> pd.DataFrame:
    """Feature rows for ``dates``: past values at each lag, weekday dummies, time of year.

    ``history`` must contain every date the lags point to. For training, ``dates`` are days
    we already know; when forecasting, the newest lags are earlier forecasts (see
    ``models.svr_forecast``).
    """
    rows = {f"lag_{lag}": history.reindex(dates - pd.Timedelta(days=lag)).to_numpy()
            for lag in lags}
    frame = pd.DataFrame(rows, index=dates)
    return pd.concat([frame, day_of_week_dummies(dates), fourier_terms(dates, k=2)], axis=1)
