"""Altair charts for app.py. Each function takes tidy pandas data and returns a chart."""

import altair as alt
import pandas as pd

BLUE = "#0B3D91"
SAFFRON = "#E8730C"
GREEN = "#138808"
GREY = "#8A94A6"
REGION_COLORS = {"North": "#0B3D91", "West": "#E8730C", "South": "#138808", "East": "#7A5AA6",
                 "North-East": "#C0392B"}


def forecast_chart(history: pd.Series, forecast: pd.DataFrame,
                   actual_after: pd.Series | None = None) -> alt.Chart:
    """Recent history, the forecast with its interval band and, if known, what really happened."""
    past = history.rename("MU").rename_axis("date").reset_index().assign(series="history")
    future = forecast.rename_axis("date").reset_index()
    band = alt.Chart(future).mark_area(opacity=0.25, color=SAFFRON).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("lower:Q", title="MU per day", scale=alt.Scale(zero=False)),
        y2="upper:Q",
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("lower:Q", format=",.1f", title="90% low"),
                 alt.Tooltip("upper:Q", format=",.1f", title="90% high")],
    )
    lines = [
        alt.Chart(past).mark_line(color=BLUE, strokeWidth=1.5).encode(
            x="date:T", y="MU:Q",
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("MU:Q", format=",.1f", title="actual")]),
        alt.Chart(future).mark_line(color=SAFFRON, strokeWidth=2.5,
                                    point=alt.OverlayMarkDef(color=SAFFRON, size=40)).encode(
            x="date:T", y="mean:Q",
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("mean:Q", format=",.1f", title="forecast")]),
    ]
    if actual_after is not None and len(actual_after):
        after = actual_after.rename("MU").rename_axis("date").reset_index()
        lines.append(alt.Chart(after).mark_line(color=GREEN, strokeDash=[5, 3], strokeWidth=2).encode(
            x="date:T", y="MU:Q",
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("MU:Q", format=",.1f", title="what happened")]))
    return alt.layer(band, *lines).properties(height=340)


def counterfactual_chart(daily: pd.DataFrame, context: pd.Series) -> alt.Chart:
    """Actual demand around the lockdown vs the no-lockdown counterfactual and its interval."""
    window = daily.copy()
    actual = context.rename("MU").rename_axis("date").reset_index()
    band = alt.Chart(window).mark_area(opacity=0.2, color=BLUE).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("lower:Q", title="MU per day", scale=alt.Scale(zero=False)),
        y2="upper:Q",
    )
    expected = alt.Chart(window).mark_line(color=BLUE, strokeWidth=2, strokeDash=[6, 3]).encode(
        x="date:T", y="counterfactual:Q",
        tooltip=[alt.Tooltip("date:T"),
                 alt.Tooltip("counterfactual:Q", format=",.1f", title="expected without lockdown"),
                 alt.Tooltip("lower:Q", format=",.1f", title="90% low"),
                 alt.Tooltip("upper:Q", format=",.1f", title="90% high")],
    )
    real = alt.Chart(actual).mark_line(color=SAFFRON, strokeWidth=1.8).encode(
        x="date:T", y="MU:Q",
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("MU:Q", format=",.1f", title="actual")],
    )
    start = alt.Chart(pd.DataFrame({"date": [pd.Timestamp("2020-03-25")]})).mark_rule(
        color="#C0392B", strokeWidth=1.5).encode(x="date:T")
    return alt.layer(band, expected, real, start).properties(height=340)


def drop_chart(impact: pd.DataFrame, highlight: str | None = None) -> alt.Chart:
    """Horizontal bars of the % change per state, with the 90% interval as a black whisker."""
    data = impact.sort_values("change_%").copy()
    data["selected"] = data["state"] == highlight
    order = data["state"].tolist()
    y = alt.Y("state:N", sort=order, title=None,
              axis=alt.Axis(labelLimit=220, labelOverlap=False))
    bars = alt.Chart(data).mark_bar().encode(
        x=alt.X("change_%:Q", title="% change vs no-lockdown counterfactual, 25 Mar - 30 Jun 2020"),
        y=y,
        color=alt.Color("region:N", scale=alt.Scale(domain=list(REGION_COLORS),
                                                     range=list(REGION_COLORS.values())),
                        legend=alt.Legend(title="Grid region", orient="bottom")),
        opacity=alt.condition("datum.selected", alt.value(1.0), alt.value(0.75)),
        tooltip=[alt.Tooltip("state:N"), alt.Tooltip("region:N"),
                 alt.Tooltip("change_%:Q", format="+.1f", title="estimate %"),
                 alt.Tooltip("low_%:Q", format="+.1f", title="90% low"),
                 alt.Tooltip("high_%:Q", format="+.1f", title="90% high")],
    )
    whiskers = alt.Chart(data).mark_rule(color="black", strokeWidth=1).encode(
        x="low_%:Q", x2="high_%:Q", y=y)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="black").encode(x="x:Q")
    return alt.layer(bars, whiskers, zero).properties(height=max(280, 24 * len(data)))


def recovery_chart(recovery: pd.DataFrame, names: list[str]) -> alt.Chart:
    """Monthly demand compared with the same month of 2019, for a few series."""
    data = (recovery[names].rename_axis("month").reset_index()
            .melt(id_vars="month", var_name="series", value_name="change"))
    line = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y")),
        y=alt.Y("change:Q", title="% vs same month of 2019"),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("month:T", format="%B %Y"), alt.Tooltip("series:N"),
                 alt.Tooltip("change:Q", format="+.1f", title="% vs 2019")],
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="black").encode(y="y:Q")
    return alt.layer(zero, line).properties(height=300)
