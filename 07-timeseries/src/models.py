"""Forecasting models, from the simplest to the most flexible, and the lockdown counterfactual.

All India-track models work on the logarithm of daily energy met. On a log scale a 5% change is
the same size for Sikkim (1 MU) and Maharashtra (450 MU), and forecasts turned back with exp()
can never go below zero.

Short-term forecasts (7-14 days ahead):
- naive: tomorrow = today,
- seasonal naive: next Monday = last Monday (a 7-day season),
- SARIMA: seasonal ARIMA with a weekly season (statsmodels),
- SVR: support vector regression on lag and calendar features. It predicts the change from the
  same weekday last week, one day at a time.

Long-term counterfactual (what demand would have been without the lockdown, months ahead):
- harmonic regression: trend + yearly waves + weekday effects, with AR(2) errors,
- last-year baseline: the same weekday 52 weeks earlier, scaled by this year's growth.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features import calendar_features, lag_features

SARIMA_ORDER = (2, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 0, 1, 7)
DAY = pd.Timedelta(days=1)


def _future(history: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(history.index[-1] + DAY, periods=horizon, freq="D")


# ------------------------------------------------------------------ baselines


def naive_forecast(history: pd.Series, horizon: int) -> pd.Series:
    """Every future day equals the last known day."""
    return pd.Series(history.iloc[-1], index=_future(history, horizon))


def seasonal_naive_forecast(history: pd.Series, horizon: int, season: int = 7) -> pd.Series:
    """Every future day equals the same weekday in the last known week."""
    last_season = history.iloc[-season:].to_numpy()
    values = np.resize(last_season, horizon)
    return pd.Series(values, index=_future(history, horizon))


# --------------------------------------------------------------------- SARIMA


def sarima_model(log_history: pd.Series, order=SARIMA_ORDER,
                 seasonal_order=SARIMA_SEASONAL_ORDER) -> SARIMAX:
    """An (unfitted) SARIMA model on a daily log series."""
    series = log_history.asfreq("D")
    return SARIMAX(series, order=order, seasonal_order=seasonal_order)


def fit_sarima(log_history: pd.Series, order=SARIMA_ORDER,
               seasonal_order=SARIMA_SEASONAL_ORDER) -> np.ndarray:
    """Estimate SARIMA parameters (slow: an optimiser runs). Returns the parameter vector."""
    result = sarima_model(log_history, order, seasonal_order).fit(disp=False, maxiter=200)
    return np.asarray(result.params)


def sarima_forecast(params, log_history: pd.Series, horizon: int, alpha: float = 0.2,
                    order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL_ORDER) -> pd.DataFrame:
    """Fast refit: apply already-estimated ``params`` to any history and forecast.

    Running the Kalman filter with fixed parameters takes milliseconds, so the app can forecast
    from any date without re-estimating. Returns mean, lower and upper on the original (MU)
    scale; the interval holds 1 - alpha of outcomes if the model is right.
    """
    model = sarima_model(log_history, order, seasonal_order)
    result = model.filter(np.asarray(params))
    forecast = result.get_forecast(horizon)
    bounds = forecast.conf_int(alpha=alpha).to_numpy()
    index = _future(log_history, horizon)
    return pd.DataFrame(
        {
            "mean": np.exp(forecast.predicted_mean.to_numpy()),
            "lower": np.exp(bounds[:, 0]),
            "upper": np.exp(bounds[:, 1]),
        },
        index=index,
    )


def save_sarima_params(params: dict[str, np.ndarray], path: Path, **info) -> None:
    """Store one parameter vector per state as JSON, with the model orders."""
    payload = {
        "order": list(SARIMA_ORDER),
        "seasonal_order": list(SARIMA_SEASONAL_ORDER),
        **info,
        "params": {state: [float(v) for v in values] for state, values in params.items()},
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_sarima_params(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["params"] = {state: np.array(v) for state, v in payload["params"].items()}
    return payload


def walk_forward_sarima(train: pd.Series, test: pd.Series, order, seasonal_order,
                        horizon: int = 3, window: int = 720) -> pd.DataFrame:
    """Walk-forward validation, as in lesson 2 (ARIMA).

    At every test step: fit SARIMA on the latest ``window`` values, forecast ``horizon`` steps,
    then slide the window one step forward to include the real next value. Returns one row
    per start time and step ahead (``h`` = 1..horizon) with the forecast and the actual value.
    """
    history = list(train.to_numpy()[-window:])
    values = test.to_numpy()
    rows = []
    for t in range(len(values) - horizon + 1):
        fitted = SARIMAX(history, order=order, seasonal_order=seasonal_order).fit(disp=False)
        forecast = fitted.forecast(steps=horizon)
        for h in range(horizon):
            rows.append({"timestamp": test.index[t], "h": h + 1,
                         "forecast": forecast[h], "actual": values[t + h]})
        history.append(values[t])
        history.pop(0)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ SVR


SVR_LAGS = (1, 2, 3, 7, 14, 21)


def _svr_inputs(log_history: pd.Series, dates: pd.DatetimeIndex, lags) -> tuple:
    """Features relative to the same weekday last week, plus that weekday's value.

    Every lag becomes "how much higher was day t-k than day t-7", and the target is
    "how much higher is today than day t-7". Week-over-week changes are roughly stationary
    (no trend, no yearly swing), which is what an RBF kernel handles well: it cannot
    extrapolate a level it has never seen.
    """
    X = lag_features(log_history, dates, lags)
    base = X["lag_7"].to_numpy()
    for lag in lags:
        if lag != 7:
            X[f"lag_{lag}"] = X[f"lag_{lag}"] - base
    return X.drop(columns="lag_7").to_numpy(), base


def fit_svr(log_history: pd.Series, lags=SVR_LAGS, C: float = 1.0, epsilon: float = 0.02,
            gamma="scale"):
    """SVR (RBF kernel) that predicts today's log demand minus last week's, from lag changes
    and calendar columns. C and epsilon were tuned on Oct-Dec 2019 (notebook 02).

    The scaler gives every column mean 0 and spread 1 first: the RBF kernel measures distances,
    so columns with bigger numbers would otherwise dominate.
    """
    if 7 not in lags:
        raise ValueError("the SVR needs lag 7: it predicts the change from last week")
    dates = log_history.index[max(lags):]
    X, base = _svr_inputs(log_history, dates, lags)
    model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma))
    model.fit(X, log_history.loc[dates].to_numpy() - base)
    model.lags_ = tuple(lags)
    return model


def svr_forecast(model, log_history: pd.Series, horizon: int) -> pd.Series:
    """Recursive forecast: predict tomorrow, append it to the history, predict the next day.

    Returns values on the original (MU) scale.
    """
    history = log_history.copy()
    for date in _future(log_history, horizon):
        X, base = _svr_inputs(history, pd.DatetimeIndex([date]), model.lags_)
        history.loc[date] = base[0] + model.predict(X)[0]
    return np.exp(history.iloc[-horizon:])


# ------------------------------------------------------------ counterfactual


@dataclass
class HarmonicRegression:
    """log(demand) = trend + yearly Fourier waves + weekday effects + AR(2) error.

    Fitted by least squares in two steps, so it takes milliseconds: first the regression, then
    an AR(2) model on what the regression leaves over (the residuals). The AR part carries
    "the last few days were unusually high" forward and fades out within a couple of weeks.
    """

    start: pd.Timestamp
    k: int = 4
    coef: np.ndarray | None = None
    ar: np.ndarray | None = None
    last_resid: np.ndarray | None = None
    last_date: pd.Timestamp | None = None

    def design(self, index: pd.DatetimeIndex) -> np.ndarray:
        features = calendar_features(index, self.start, self.k).to_numpy()
        return np.column_stack([np.ones(len(index)), features])

    def fit(self, log_history: pd.Series) -> "HarmonicRegression":
        X = self.design(log_history.index)
        y = log_history.to_numpy()
        self.coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ self.coef
        lagged = np.column_stack([resid[1:-1], resid[:-2]])
        self.ar, *_ = np.linalg.lstsq(lagged, resid[2:], rcond=None)
        self.last_resid = resid[-2:]
        self.last_date = log_history.index[-1]
        return self

    def predict(self, index: pd.DatetimeIndex) -> pd.Series:
        """Forecast for future dates (on the MU scale). ``index`` must start after the fit."""
        steps = (index[-1] - self.last_date).days
        recent = list(self.last_resid)
        for _ in range(steps):
            recent.append(self.ar[0] * recent[-1] + self.ar[1] * recent[-2])
        days = (index - self.last_date).days.to_numpy()
        resid = np.array(recent)[1 + days]
        return pd.Series(np.exp(self.design(index) @ self.coef + resid), index=index)


def harmonic_counterfactual(series: pd.Series, train_end, dates: pd.DatetimeIndex,
                            train_start=None, k: int = 4) -> pd.Series:
    """Fit on ``series`` up to ``train_end`` and forecast ``dates`` (MU)."""
    history = np.log(series.loc[train_start:train_end])
    model = HarmonicRegression(start=history.index[0], k=k).fit(history)
    return model.predict(dates)


def last_year_counterfactual(series: pd.Series, train_end, dates: pd.DatetimeIndex,
                             growth_days: int = 70) -> pd.Series:
    """Same weekday 52 weeks (364 days) earlier, times this year's growth.

    Growth = demand in the ``growth_days`` before ``train_end`` divided by demand in the same
    days 52 weeks earlier.
    """
    train_end = pd.Timestamp(train_end)
    recent = series.loc[train_end - pd.Timedelta(days=growth_days - 1):train_end]
    year_before = series.reindex(recent.index - pd.Timedelta(days=364))
    growth = recent.sum() / year_before.sum()
    base = series.reindex(dates - pd.Timedelta(days=364)).to_numpy()
    return pd.Series(base * growth, index=dates)


COUNTERFACTUALS = {
    "Harmonic regression": harmonic_counterfactual,
    "Last year x growth": last_year_counterfactual,
}
