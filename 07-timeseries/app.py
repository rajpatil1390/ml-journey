"""Urja Drishti: Streamlit app for module 07 (Time Series Forecasting).

Pick a state (or All India) to see its daily electricity demand, a 7- or 14-day forecast with
a 90% interval, and an estimate of how much the COVID-19 lockdown cut its demand.

Everything the app needs is committed: the Grid-India data slice in data/ and the saved model
parameters and lockdown results in models/ (written by notebooks/02_urja_drishti.ipynb).

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 07-timeseries/app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import streamlit as st

from src import charts
from src.data import NATIONAL, STATE_NAMES, load_india, region_of, to_wide
from src.evaluation import WINDOW_DAYS, mape, monthly_vs_2019
from src.models import load_sarima_params, sarima_forecast

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"
PARAMS_PATH = MODELS_DIR / "sarima_params.json"
CARD_PATH = MODELS_DIR / "model_card.json"
INTERVAL_ALPHA = 0.1  # 90% interval
LARGE_STATE_MU = 50  # "large" = counterfactual of at least 50 MU a day


@st.cache_resource
def load_models() -> tuple[dict, dict]:
    """SARIMA parameters per series and the model card, loaded once per server process."""
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    return load_sarima_params(PARAMS_PATH), card


@st.cache_data
def load_demand() -> pd.DataFrame:
    """Daily energy met (MU), one column per state plus All India."""
    return to_wide(load_india())


@st.cache_data
def load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    impact = pd.read_csv(MODELS_DIR / "lockdown_impact.csv")
    daily = pd.read_csv(MODELS_DIR / "lockdown_daily.csv", parse_dates=["date"])
    holdout = pd.read_csv(MODELS_DIR / "holdout_scores.csv")
    return impact, daily, holdout


@st.cache_data
def forecast(state: str, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Forecast ``horizon`` days after ``origin`` from the saved parameters (no refitting)."""
    payload, _ = load_models()
    history = np.log(load_demand()[state].loc[:origin])
    return sarima_forecast(payload["params"][state], history, horizon, alpha=INTERVAL_ALPHA,
                           order=tuple(payload["order"]),
                           seasonal_order=tuple(payload["seasonal_order"]))


def label(state: str) -> str:
    return "All India" if state == NATIONAL else f"{state} · {region_of(state)}"


st.set_page_config(page_title="Urja Drishti", page_icon="⚡", layout="wide")
st.title("⚡ Urja Drishti")
st.caption(
    "India's daily electricity demand, state by state: a short-term forecast and an estimate of "
    "the COVID-19 lockdown's impact. ML Journey · Module 07: Time Series Forecasting"
)

payload, card = load_models()
demand = load_demand()
impact, daily, holdout = load_results()
first_day, last_day = demand.index.min(), demand.index.max()

trained_with = card["versions"]["statsmodels"]
if trained_with != statsmodels.__version__:
    st.warning(f"The saved models were made with statsmodels {trained_with}, but "
               f"{statsmodels.__version__} is installed. Forecasts may differ slightly.")

with st.sidebar:
    st.header("Choose")
    state = st.selectbox("State or All India", [NATIONAL, *sorted(STATE_NAMES)],
                         format_func=label, key="state")
    horizon = st.segmented_control("Forecast horizon", [7, 14], default=14, required=True,
                                   format_func=lambda days: f"{days} days", key="horizon")
    origin = st.date_input(
        "Forecast from (last known day)", value=last_day.date(),
        min_value=(first_day + pd.Timedelta(days=60)).date(), max_value=last_day.date(),
        key="origin",
        help="Pick a past date to replay a forecast and compare it with what really happened.",
    )
    st.divider()
    st.caption(
        "Data: Grid-India (POSOCO) daily Power Supply Position reports, collated by "
        "[Robbie Andrew](https://robbieandrew.github.io/india/). 1 MU = 1 million kWh."
    )

origin = pd.Timestamp(origin)
series = demand[state]
tab_forecast, tab_lockdown, tab_states = st.tabs(
    [":material/show_chart: Forecast", ":material/lock: Lockdown impact",
     ":material/bar_chart: Drop by state"]
)

# ------------------------------------------------------------------ forecast
with tab_forecast:
    st.subheader(f"{label(state)}: the next {horizon} days")
    result = forecast(state, origin, horizon)
    actual_after = series.reindex(result.index).dropna()
    scores = holdout[(holdout["state"] == state) & (holdout["model"] == "SARIMA")].iloc[0]

    next_day = result.iloc[0]
    cards = st.columns(4)
    cards[0].metric("Last known day", f"{series.loc[origin]:,.1f} MU", border=True,
                    help=f"Energy met on {origin:%d %b %Y}")
    cards[1].metric("Next day (forecast)", f"{next_day['mean']:,.1f} MU", border=True,
                    help=f"90% interval {next_day['lower']:,.1f} to {next_day['upper']:,.1f} MU")
    cards[2].metric(f"{horizon}-day total (forecast)", f"{result['mean'].sum():,.0f} MU",
                    border=True)
    cards[3].metric("Holdout MAPE (14 days)", f"{scores['MAPE %']:.1f}%", border=True,
                    help="How far off SARIMA was, on average, on Jan-Feb 2020 (before the lockdown).")

    history = series.loc[origin - pd.Timedelta(days=120):origin]
    st.altair_chart(charts.forecast_chart(history, result, actual_after),
                    alt=f"{label(state)}: last 120 days of demand and a {horizon}-day forecast")
    if len(actual_after) == horizon:
        st.success(f"Replay: this forecast was {mape(actual_after, result['mean']):.1f}% off on "
                   f"average (MAPE) over the {horizon} days that followed (green dashed line).",
                   icon=":material/fact_check:")
    elif len(actual_after) == 0:
        st.info(f"The data end on {last_day:%d %B %Y}, so this forecast covers days the app has "
                "no actuals for. Pick an earlier date in the sidebar to compare a forecast with "
                "what really happened.", icon=":material/info:")
    st.caption(
        "Model: SARIMA(2,1,1)(1,0,1,7) on log demand, one per state, fitted on 2017-2021. The "
        "saffron band is the 90% prediction interval: the range the model expects the real value "
        "to fall in 9 times out of 10."
    )
    with st.expander("How the four models compared (holdout, Jan-Feb 2020)"):
        table = holdout[holdout["state"] == state][["model", "MAPE %", "RMSE MU"]]
        st.dataframe(table.sort_values("MAPE %"), hide_index=True,
                     column_config={"MAPE %": st.column_config.NumberColumn(format="%.2f"),
                                    "RMSE MU": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Every Wednesday from 1 Jan to 26 Feb 2020, each model forecast the next 14 "
                   "days using only data up to that day. Lower is better.")

# ------------------------------------------------------------------ lockdown
by_state = impact[impact["state"] != NATIONAL]
row = impact.set_index("state").loc[state]
with tab_lockdown:
    st.subheader(f"{label(state)}: demand during the lockdown vs a no-lockdown estimate")
    st.warning(
        "The 'no-lockdown' line is a model estimate (a counterfactual), not a measurement: nobody "
        "can observe a 2020 without the lockdown. It also cannot separate the lockdown from "
        "weather, so a cooler or rainier spell counts as part of the drop.",
        title="This is an estimate", icon=":material/science:",
    )
    cards = st.columns(4)
    cards[0].metric("Estimated change, 25 Mar - 30 Jun 2020", f"{row['change_%']:+.1f}%",
                    border=True, help=f"90% interval {row['low_%']:+.1f}% to {row['high_%']:+.1f}%")
    cards[1].metric("90% interval", f"{row['low_%']:+.1f}% to {row['high_%']:+.1f}%", border=True)
    cards[2].metric("Actual demand", f"{row['actual_MU']:,.0f} MU", border=True)
    cards[3].metric("Expected without lockdown", f"{row['counterfactual_MU']:,.0f} MU",
                    border=True)

    state_daily = daily[daily["state"] == state].set_index("date")
    context = series.loc["2020-01-01":"2020-07-31"]
    st.altair_chart(charts.counterfactual_chart(state_daily.reset_index(), context),
                    alt=f"{label(state)}: actual demand in 2020 vs the no-lockdown counterfactual")
    st.caption(
        "Saffron: actual demand. Blue dashed: expected without the lockdown, from a model trained "
        "on 2017 to 14 March 2020 (trend, yearly seasons, weekdays); blue band: its 90% interval. "
        "Red line: national lockdown, 25 March 2020."
    )

    months = pd.DataFrame({
        "month": ["25-31 Mar", "April", "May", "June"],
        "change %": [row["change_Mar_%"], row["change_Apr_%"], row["change_May_%"],
                     row["change_Jun_%"]],
    })
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Month by month**")
        st.dataframe(months, hide_index=True,
                     column_config={"change %": st.column_config.NumberColumn(format="%+.1f")})
    with right:
        st.markdown("**Recovery: each month vs the same month of 2019**")
        recovery = monthly_vs_2019(demand)
        names = [NATIONAL] if state == NATIONAL else [NATIONAL, state]
        st.altair_chart(charts.recovery_chart(recovery, names),
                        alt=f"Monthly demand in 2020-2021 compared with 2019 for {', '.join(names)}")

    st.markdown("**State ranking: biggest estimated drop first**")
    ranking = by_state.sort_values("change_%")[["state", "region", "change_%", "low_%", "high_%"]]
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    st.dataframe(
        ranking, hide_index=True, height=320,
        column_config={
            "change_%": st.column_config.NumberColumn("estimate %", format="%+.1f"),
            "low_%": st.column_config.NumberColumn("90% low", format="%+.1f"),
            "high_%": st.column_config.NumberColumn("90% high", format="%+.1f"),
        },
    )

# ------------------------------------------------------------ drop by state
with tab_states:
    st.subheader("Estimated lockdown drop by state, 25 March - 30 June 2020")
    show = st.segmented_control(
        "Show", ["All 34 states and UTs", f"Large states (≥ {LARGE_STATE_MU} MU a day)"],
        default="All 34 states and UTs", required=True, key="show",
    )
    shown = by_state
    if show.startswith("Large"):
        shown = by_state[by_state["counterfactual_MU"] / WINDOW_DAYS >= LARGE_STATE_MU]
    st.altair_chart(charts.drop_chart(shown, highlight=state),
                    alt="Estimated % change in electricity demand by state during the lockdown")
    regions = by_state.groupby("region")[["actual_MU", "counterfactual_MU"]].sum()
    regions["change %"] = (regions["actual_MU"] / regions["counterfactual_MU"] - 1) * 100
    regions[["actual_MU", "counterfactual_MU"]] = regions[["actual_MU", "counterfactual_MU"]].round()
    st.dataframe(regions.sort_values("change %").reset_index(), hide_index=True,
                 column_config={"actual_MU": st.column_config.NumberColumn("actual MU",
                                                                          format="localized"),
                                "counterfactual_MU": st.column_config.NumberColumn(
                                    "expected MU", format="localized"),
                                "change %": st.column_config.NumberColumn(format="%.1f")})
    st.caption(
        "Bars: estimated change, black whiskers: 90% interval. A whisker that crosses 0% means the "
        "state's normal ups and downs are as large as the estimated effect. Industrial and "
        "commercial areas fell most; farm demand (irrigation pumps) kept running."
    )
