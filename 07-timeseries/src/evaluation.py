"""How good is a forecast? Metrics, stationarity tests, backtests and the lockdown summary.

- MAPE (mean absolute percentage error): the average of |actual - forecast| / actual, as a
  percentage. "On average the forecast is off by x%." Easy to compare across states.
- RMSE (root mean squared error): the square root of the average squared error, in MU. Big
  misses count extra, and the number is in the series' own unit.
- A backtest replays history: stand at a past date, forecast with only what was known then,
  and score the forecast against what really happened.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

LEAD_DAYS = 11       # 2020-03-14 (last training day) -> 2020-03-25 (lockdown starts)
WINDOW_DAYS = 98     # 2020-03-25 -> 2020-06-30, both included


def mape(actual, forecast) -> float:
    """Mean absolute percentage error, in percent."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.mean(np.abs(actual - forecast) / np.abs(actual)) * 100)


def rmse(actual, forecast) -> float:
    """Root mean squared error, in the unit of the series."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


# -------------------------------------------------------------- stationarity


def stationarity_tests(series: pd.Series) -> dict:
    """ADF and KPSS tests, which ask the question from opposite sides.

    - ADF: null hypothesis "the series has a unit root" (it wanders, not stationary).
      A small p-value (< 0.05) is evidence that it IS stationary.
    - KPSS: null hypothesis "the series is stationary". A small p-value is evidence that it
      is NOT. (statsmodels reports KPSS p-values only between 0.01 and 0.1.)
    The series counts as stationary when both agree: ADF p < 0.05 and KPSS p >= 0.05.
    """
    values = pd.Series(series).dropna().to_numpy()
    adf_p = adfuller(values, autolag="AIC")[1]
    kpss_p = kpss(values, regression="c", nlags="auto")[1]
    return {
        "ADF p-value": round(float(adf_p), 4),
        "KPSS p-value": round(float(kpss_p), 4),
        "stationary": bool(adf_p < 0.05 and kpss_p >= 0.05),
    }


# ------------------------------------------------------------------ backtest

Forecaster = Callable[[pd.Series, int], pd.Series]


def backtest(series: pd.Series, forecasters: dict[str, Forecaster], origins, horizon: int
             ) -> pd.DataFrame:
    """Rolling-origin backtest.

    For each origin date, every forecaster sees the series up to and including that date and
    forecasts the next ``horizon`` days. Returns one row per origin, model and forecast day.
    """
    rows = []
    for origin in pd.DatetimeIndex(origins):
        history = series.loc[:origin]
        actual = series.loc[origin + pd.Timedelta(days=1):].iloc[:horizon]
        for name, forecaster in forecasters.items():
            forecast = pd.Series(forecaster(history, horizon)).reindex(actual.index)
            rows.append(pd.DataFrame({
                "origin": origin,
                "model": name,
                "date": actual.index,
                "h": np.arange(1, len(actual) + 1),
                "actual": actual.to_numpy(),
                "forecast": forecast.to_numpy(),
            }))
    return pd.concat(rows, ignore_index=True)


def score(results: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    """MAPE (%) and RMSE (MU) of a backtest, per model (or any other grouping)."""
    return (
        results.groupby(list(by))
        .apply(lambda g: pd.Series({"MAPE %": mape(g["actual"], g["forecast"]),
                                    "RMSE MU": rmse(g["actual"], g["forecast"])}),
               include_groups=False)
        .sort_values("MAPE %")
    )


# ------------------------------------------------------------ counterfactual


def placebo_errors(series: pd.Series, method, origins, lead: int = LEAD_DAYS,
                   length: int = WINDOW_DAYS) -> pd.DataFrame:
    """Run a counterfactual method on windows where nothing special happened.

    For each origin: train up to the origin, skip ``lead`` days, forecast ``length`` days and
    compare with what really happened. A good method gets a "drop" near 0% here. Returns per
    origin the error of the window total, the daily MAPE and the daily log errors.
    """
    rows = []
    for origin in pd.DatetimeIndex(origins):
        dates = pd.date_range(origin + pd.Timedelta(days=lead), periods=length, freq="D")
        forecast = method(series, origin, dates)
        actual = series.reindex(dates)
        rows.append({
            "origin": origin,
            "total_error": actual.sum() / forecast.sum() - 1,
            "daily_mape": mape(actual, forecast),
            "log_errors": np.log(actual.to_numpy() / forecast.to_numpy()),
        })
    return pd.DataFrame(rows)


def lockdown_effect(actual: pd.Series, counterfactual: pd.Series, placebo: pd.DataFrame,
                    level: float = 0.9) -> dict:
    """Percentage change of actual vs counterfactual demand over the window, with an interval.

    The placebo windows tell us how wrong the method is in normal times: if its total missed
    by e (actual / forecast - 1), the true no-lockdown demand is about counterfactual x (1 + e).

    - estimate: uses the median miss e, so a method that usually over-forecasts is corrected,
    - interval: uses the misses that leave out the 5% most extreme on each side (for 90%).
    ``model_change_%`` is the uncorrected model result, for reference.
    """
    tail = (1 - level) / 2
    misses = placebo["total_error"]
    e_low, e_mid, e_high = np.quantile(misses, [tail, 0.5, 1 - tail])
    total_actual, total_cf = actual.sum(), counterfactual.sum()
    bounds = sorted([total_actual / (total_cf * (1 + e)) - 1 for e in (e_low, e_high)])
    return {
        "actual_MU": total_actual,
        "counterfactual_MU": total_cf * (1 + e_mid),
        "change_%": (total_actual / (total_cf * (1 + e_mid)) - 1) * 100,
        "low_%": bounds[0] * 100,
        "high_%": bounds[1] * 100,
        "model_change_%": (total_actual / total_cf - 1) * 100,
    }


def lockdown_study(wide: pd.DataFrame, method, train_end, start, end, placebo_origins,
                   level: float = 0.9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counterfactual vs actual for every column of ``wide`` (All India and each state).

    Returns (impact, daily):
    - impact: one row per series with the % change over [start, end], its interval, the
      uncorrected model change, the placebo error of the method and the change per month,
    - daily: one row per series and day with actual, counterfactual, lower and upper.
    """
    dates = pd.date_range(start, end, freq="D")
    lead = (pd.Timestamp(start) - pd.Timestamp(train_end)).days
    rows, daily = [], []
    for name in wide.columns:
        series = wide[name]
        placebo = placebo_errors(series, method, placebo_origins, lead=lead, length=len(dates))
        counterfactual = method(series, train_end, dates)
        actual = series.reindex(dates)
        effect = lockdown_effect(actual, counterfactual, placebo, level)
        band = daily_band(counterfactual, placebo, level)
        band.insert(0, "actual", actual)
        monthly = band.groupby(band.index.to_period("M"))[["actual", "counterfactual"]].sum()
        by_month = (monthly["actual"] / monthly["counterfactual"] - 1) * 100
        rows.append({
            "state": name,
            **effect,
            "placebo_bias_%": float(np.median(placebo["total_error"]) * 100),
            "placebo_daily_MAPE_%": float(placebo["daily_mape"].mean()),
            **{f"change_{period.strftime('%b')}_%": value for period, value in by_month.items()},
        })
        daily.append(band.rename_axis("date").reset_index().assign(state=name))
    impact = pd.DataFrame(rows)
    daily = pd.concat(daily, ignore_index=True)
    return impact, daily[["date", "state", "actual", "counterfactual", "lower", "upper"]]


def monthly_vs_2019(wide: pd.DataFrame, years=(2020, 2021)) -> pd.DataFrame:
    """Each month's total demand compared with the same month of 2019, in percent.

    A simple way to follow the recovery after the lockdown. February 2020 has one day more
    than February 2019, so it reads about 3.5% high.
    """
    monthly = wide.resample("MS").sum()
    base = monthly[monthly.index.year == 2019]
    rows = []
    for year in years:
        current = monthly[monthly.index.year == year]
        change = (current.to_numpy() / base.to_numpy()[: len(current)] - 1) * 100
        rows.append(pd.DataFrame(change, index=current.index, columns=wide.columns))
    return pd.concat(rows).rename_axis("month")


def daily_band(counterfactual: pd.Series, placebo: pd.DataFrame, level: float = 0.9
               ) -> pd.DataFrame:
    """Daily counterfactual (corrected by the median placebo miss) and its interval, from the
    placebo windows' daily errors."""
    tail = (1 - level) / 2
    errors = np.concatenate(placebo["log_errors"].to_list())
    q_low, q_high = np.quantile(errors, [tail, 1 - tail])
    e_mid = np.median(placebo["total_error"])
    return pd.DataFrame({
        "counterfactual": counterfactual * (1 + e_mid),
        "lower": counterfactual * np.exp(q_low),
        "upper": counterfactual * np.exp(q_high),
    })
