"""Unit tests for src/: data loading, the Kaggle date check, features, models and evaluation.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 07-timeseries/tests/test_src.py

Everything runs from committed files; no network.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import statsmodels

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.data import (  # noqa: E402
    INDIA_CSV,
    NATIONAL,
    STATE_NAMES,
    STATES,
    gap_report,
    kaggle_days,
    load_energy,
    load_india,
    load_kaggle,
    match_to_reference,
    region_of,
    to_wide,
    weekly_blocks,
)
from src.download import build_slice  # noqa: E402
from src.evaluation import (  # noqa: E402
    backtest,
    lockdown_effect,
    mape,
    monthly_vs_2019,
    placebo_errors,
    rmse,
    stationarity_tests,
)
from src.features import (  # noqa: E402
    day_of_week_dummies,
    fourier_terms,
    lag_features,
    sliding_window,
)
from src.models import (  # noqa: E402
    HarmonicRegression,
    last_year_counterfactual,
    load_sarima_params,
    naive_forecast,
    sarima_forecast,
    seasonal_naive_forecast,
)

MODELS_DIR = MODULE_DIR / "models"


# --------------------------------------------------------------------- data


def test_committed_slice_has_only_date_state_and_energy_met():
    india = load_india()
    assert list(india.columns) == ["date", "state", "energy_met_mu"]
    assert india["date"].min() == pd.Timestamp("2017-01-01")
    assert india["date"].max() == pd.Timestamp("2021-12-31")
    assert set(india["state"]) == {NATIONAL, *STATE_NAMES}
    assert len(STATE_NAMES) == 34
    assert india["energy_met_mu"].notna().all()
    assert INDIA_CSV.stat().st_size < 5_000_000


def test_to_wide_gives_every_day_and_no_gaps():
    india = load_india()
    wide = to_wide(india)
    assert wide.shape == (1826, 35)
    assert pd.infer_freq(wide.index) == "D"
    assert wide.notna().all().all()
    assert (wide > 0).all().all()
    assert list(wide.columns)[0] == NATIONAL
    assert gap_report(india).max() <= 3  # at most 3 filled days per state
    states_share = (wide[STATE_NAMES].sum(axis=1) / wide[NATIONAL]).median()
    assert 0.97 < states_share < 0.99  # the rest: DVC, railways and bulk consumers


def test_regions():
    assert region_of("Punjab") == "North"
    assert region_of("Tamil Nadu") == "South"
    assert region_of("Assam") == "North-East"


def test_lesson_energy_data_is_hourly_and_complete():
    energy = load_energy()
    assert energy.shape == (26304, 2)
    assert energy["load"].notna().all()
    assert (energy.index[1] - energy.index[0]) == pd.Timedelta(hours=1)


def test_kaggle_dates_are_shuffled_weeks():
    official = load_india().pivot(index="date", columns="state", values="energy_met_mu")
    days = kaggle_days(load_kaggle())
    assert days.shape == (503, 34)  # 33 states + the label column
    matched = match_to_reference(days, official)
    assert (matched["median_abs_diff_mu"] == 0).sum() >= 502
    assert (matched["label"] == matched["true_date"]).sum() == 3
    blocks = weekly_blocks(matched)
    assert (blocks["days"] == 7).sum() >= 70
    first = blocks.iloc[0]
    assert first["first_label"] == pd.Timestamp("2019-01-02")
    assert first["true_start"] == pd.Timestamp("2019-12-30")  # a Monday
    lockdown_week = blocks[blocks["first_label"] == pd.Timestamp("2019-01-30")].iloc[0]
    assert lockdown_week["true_start"] == pd.Timestamp("2020-03-29")


def test_build_slice_keeps_three_columns_and_renames_states():
    raw = pd.DataFrame({
        "yyyymmdd": [20161231, 20170101, 20170102],
        "India: EnergyMet": [3000.0, 3001.0, 3002.0],
        "UP: EnergyMet": [300.0, 301.0, np.nan],
        "Punjab: EnergyMet": [100.0, 101.0, 102.0],
        "NR: DemandMet": [1, 2, 3],
    })
    for code, _ in STATES.values():
        if f"{code}: EnergyMet" not in raw:
            raw[f"{code}: EnergyMet"] = 1.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "raw.csv"
        raw.to_csv(path, index=False)
        sliced = build_slice(path, out=None, start="2017-01-01", end="2017-01-02")
    assert list(sliced.columns) == ["date", "state", "energy_met_mu"]
    assert sliced["date"].min() == pd.Timestamp("2017-01-01")
    up = sliced[sliced["state"] == "Uttar Pradesh"]
    assert up["energy_met_mu"].tolist() == [301.0]  # the missing day is left out, not invented
    assert NATIONAL in set(sliced["state"])


# ----------------------------------------------------------------- features


def test_sliding_window_matches_lesson_shapes():
    X, y = sliding_window(np.arange(10), 5)
    assert X.shape == (6, 4) and y.shape == (6,)
    assert X[0].tolist() == [0, 1, 2, 3] and y[0] == 4


def test_calendar_features():
    index = pd.date_range("2019-01-01", "2020-12-31", freq="D")
    waves = fourier_terms(index, k=2)
    assert waves.shape == (len(index), 4)
    assert np.allclose(waves.loc["2019-01-01"], waves.loc["2020-01-01"])
    dummies = day_of_week_dummies(index)
    assert (dummies.sum(axis=1) <= 1).all()
    assert dummies.loc["2019-01-06", "sun"] == 1  # a Sunday


def test_lag_features_look_back_in_time():
    series = pd.Series(np.arange(30.0), index=pd.date_range("2020-01-01", periods=30))
    X = lag_features(series, series.index[14:16], lags=(1, 7))
    assert X.loc["2020-01-15", "lag_1"] == 13 and X.loc["2020-01-15", "lag_7"] == 7


# ------------------------------------------------------------------- models


def weekly_series(days=800, growth=0.0):
    index = pd.date_range("2017-01-01", periods=days, freq="D")
    pattern = np.array([1.0, 1.02, 1.03, 1.03, 1.02, 0.98, 0.9])
    values = 100 * pattern[index.dayofweek] * (1 + growth) ** (np.arange(days) / 365)
    return pd.Series(values, index=index)


def test_baselines():
    series = weekly_series(28)
    assert (naive_forecast(series, 3) == series.iloc[-1]).all()
    seasonal = seasonal_naive_forecast(series, 14)
    last_week = series.iloc[-7:].to_numpy()
    assert np.allclose(seasonal.to_numpy(), np.concatenate([last_week, last_week]))


def test_harmonic_regression_recovers_trend_season_and_weekdays():
    index = pd.date_range("2017-01-01", "2020-12-31", freq="D")
    years = (index - index[0]).days.to_numpy() / 365.25
    log_y = (5 + 0.04 * years + 0.1 * np.sin(2 * np.pi * (index.dayofyear.to_numpy() - 1) / 365.25)
             - 0.05 * (index.dayofweek == 6))
    series = pd.Series(log_y, index=index)
    model = HarmonicRegression(start=index[0]).fit(series.loc[:"2019-12-31"])
    future = pd.date_range("2020-03-25", "2020-06-30")
    assert mape(np.exp(series.loc[future]), model.predict(future)) < 0.5


def test_last_year_counterfactual_with_steady_growth():
    series = weekly_series(900, growth=0.05)
    dates = pd.date_range("2019-03-25", "2019-04-30")
    forecast = last_year_counterfactual(series, "2019-03-14", dates)
    assert mape(series.loc[dates], forecast) < 0.2


def test_saved_sarima_params_forecast_with_interval():
    payload = load_sarima_params(MODELS_DIR / "sarima_params.json")
    assert set(payload["params"]) == {NATIONAL, *STATE_NAMES}
    wide = to_wide(load_india())
    result = sarima_forecast(payload["params"][NATIONAL], np.log(wide[NATIONAL]), 14, alpha=0.1)
    assert len(result) == 14 and result.index[0] == pd.Timestamp("2022-01-01")
    assert (result["lower"] < result["mean"]).all() and (result["mean"] < result["upper"]).all()
    assert result["mean"].between(2_500, 5_500).all()


# --------------------------------------------------------------- evaluation


def test_metrics():
    assert mape([100, 200], [110, 180]) == 10.0
    assert rmse([1, 2, 3], [1, 2, 5]) == np.sqrt(4 / 3)


def test_stationarity_tests_tell_noise_from_a_random_walk():
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(size=500))
    walk = noise.cumsum()
    assert stationarity_tests(noise)["stationary"]
    assert not stationarity_tests(walk)["stationary"]


def test_backtest_scores_every_origin_and_day():
    series = weekly_series(60)
    origins = pd.date_range("2017-01-29", periods=2, freq="7D")
    result = backtest(series, {"Seasonal naive": seasonal_naive_forecast}, origins, 14)
    assert len(result) == 28
    assert np.allclose(result["actual"], result["forecast"])  # a perfectly weekly series


def test_placebo_and_lockdown_effect():
    series = weekly_series(900, growth=0.05)
    origins = pd.date_range("2018-06-03", periods=3, freq="14D")
    placebo = placebo_errors(series, last_year_counterfactual, origins, lead=11, length=30)
    assert placebo["total_error"].abs().max() < 0.01
    actual = pd.Series([80.0, 80.0])
    effect = lockdown_effect(actual, pd.Series([100.0, 100.0]), placebo)
    assert abs(effect["change_%"] + 20) < 1
    assert effect["low_%"] <= effect["change_%"] <= effect["high_%"]


def test_monthly_vs_2019():
    wide = to_wide(load_india())
    recovery = monthly_vs_2019(wide)
    assert recovery.index[0] == pd.Timestamp("2020-01-01") and len(recovery) == 24
    assert recovery.loc["2020-04-01", NATIONAL] < -15  # April 2020, full lockdown


def test_saved_lockdown_results_and_model_card():
    impact = pd.read_csv(MODELS_DIR / "lockdown_impact.csv")
    assert set(impact["state"]) == {NATIONAL, *STATE_NAMES}
    india = impact.set_index("state").loc[NATIONAL]
    assert india["low_%"] <= india["change_%"] <= india["high_%"] < 0
    daily = pd.read_csv(MODELS_DIR / "lockdown_daily.csv", parse_dates=["date"])
    assert daily["date"].min() == pd.Timestamp("2020-03-25")
    assert daily["date"].max() == pd.Timestamp("2020-06-30")
    card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))
    assert card["versions"]["scikit-learn"] == sklearn.__version__
    assert card["versions"]["statsmodels"] == statsmodels.__version__


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} unit tests passed")
