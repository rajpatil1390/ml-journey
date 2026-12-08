"""Altair charts for app.py. Colours come from the navy and gold theme and were checked for
colour-blind readers; every chart also carries labels or a legend, never colour alone."""

import altair as alt
import pandas as pd

NAVY, GOLD = "#24559A", "#B8860B"
INK, GRID = "#0F2747", "#E3E8F1"
METRIC_LABELS = {
    "selection_rate": "Approval rate",
    "tpr": "TPR: approved, and the lender said yes",
    "fpr": "FPR: approved, but the lender said no",
    "accuracy": "Accuracy",
}


def _style(chart) -> alt.Chart:
    return (chart.configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domain=False, ticks=False, labelColor=INK,
                            titleColor=INK, labelFontSize=12)
            .configure_legend(labelColor=INK, title=None, orient="top", labelFontSize=12)
            .configure_header(labelColor=INK, labelFontSize=13, labelFontWeight="bold",
                              title=None))


def contribution_chart(push: pd.Series) -> alt.Chart:
    """Bars to the right push towards approval, bars to the left towards rejection."""
    data = push.rename_axis("field").reset_index(name="push")
    data["direction"] = ["Towards approval" if p >= 0 else "Towards rejection"
                         for p in data["push"]]
    bars = alt.Chart(data).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X("push:Q", title="Push on the decision (log-odds, compared with the average)"),
        y=alt.Y("field:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("direction:N", scale=alt.Scale(
            domain=["Towards approval", "Towards rejection"], range=[NAVY, GOLD])),
        tooltip=[alt.Tooltip("field:N", title="Field"),
                 alt.Tooltip("push:Q", title="Push", format="+.2f")])
    return _style(bars.properties(height=alt.Step(30)))


def before_after_chart(before: dict, after: dict) -> alt.Chart:
    """One panel per metric, one pair of bars per group."""
    rows = [{"metric": METRIC_LABELS[metric], "group": group, "model": label,
             "value": values[metric]}
            for label, result in (("Before", before), ("After", after))
            for group, values in result["groups"].items() for metric in METRIC_LABELS]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("group:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N", sort=None),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1.1], nice=False),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])))
    bars = base.mark_bar(size=24, cornerRadiusEnd=4).encode(
        color=alt.Color("model:N", sort=None,
                        scale=alt.Scale(domain=["Before", "After"], range=[NAVY, GOLD])),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("metric:N", title="Metric"),
                 alt.Tooltip("value:Q", title="Value", format=".1%")])
    labels = base.mark_text(dy=-7, fontSize=11, color=INK).encode(
        text=alt.Text("value:Q", format=".0%"))
    panel = alt.layer(bars, labels).properties(width=330, height=190)
    return _style(panel.facet(facet=alt.Facet("metric:N", sort=list(METRIC_LABELS.values())),
                              columns=2).resolve_axis(x="independent"))


def threshold_chart(thresholds: list[float], accuracy: list[float], gap: list[float],
                    chosen: float) -> alt.Chart:
    """Accuracy and the approval gap at every cut-off, with a rule at the chosen one."""
    series = {"Accuracy": accuracy, "Approval gap between groups": gap}
    data = pd.DataFrame([{"threshold": t, "series": name, "value": v}
                         for name, values in series.items()
                         for t, v in zip(thresholds, values, strict=True)])
    x = alt.X("threshold:Q", title="Cut-off",
              scale=alt.Scale(domain=[thresholds[0], thresholds[-1]], nice=False))
    y = alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))
    color = alt.Color("series:N", sort=None, legend=alt.Legend(labelLimit=300),
                      scale=alt.Scale(domain=list(series), range=[NAVY, GOLD]))
    lines = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("series:N", title="Line"),
                 alt.Tooltip("threshold:Q", title="Cut-off", format=".2f"),
                 alt.Tooltip("value:Q", title="Value", format=".1%")])
    now = alt.Chart(data[data["threshold"] == chosen])
    rule = alt.Chart(pd.DataFrame({"threshold": [chosen]})).mark_rule(
        color=INK, strokeDash=[4, 4]).encode(x=x)
    dots = now.mark_point(size=90, filled=True, opacity=1, stroke="white").encode(
        x=x, y=y, color=color)
    labels = now.mark_text(dx=8, dy=-12, align="left", color=INK, fontSize=13).encode(
        x=x, y=y, text=alt.Text("value:Q", format=".1%"))
    return _style(alt.layer(rule, lines, dots, labels).properties(height=320))


def approval_chart(groups: dict[str, float]) -> alt.Chart:
    """Approval rate of each group at one cut-off."""
    data = pd.DataFrame({"group": list(groups), "value": list(groups.values())})
    base = alt.Chart(data).encode(
        y=alt.Y("group:N", sort=None, title=None),
        x=alt.X("value:Q", title="Approved", scale=alt.Scale(domain=[0, 1.1], nice=False),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])))
    bars = base.mark_bar(size=20, cornerRadiusEnd=4, color=NAVY).encode(
        tooltip=[alt.Tooltip("group:N", title="Group"),
                 alt.Tooltip("value:Q", title="Approved", format=".1%")])
    labels = base.mark_text(dx=6, align="left", color=INK).encode(
        text=alt.Text("value:Q", format=".0%"))
    return _style(alt.layer(bars, labels).properties(height=alt.Step(42)))
