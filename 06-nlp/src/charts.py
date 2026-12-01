"""Altair charts for app.py, in the sentiment colours used everywhere in the module.

Sentiment is a polarity, so it uses a diverging pair, blue (positive) and red (negative), with a
neutral grey between them. The pair was checked for red-green colour blindness, which rules out
the usual green/red; text labels always name the class too, so colour never works alone.
"""

import altair as alt
import pandas as pd

from src.aspects import ASPECTS_BY_KEY
from src.data import LABELS

SENTIMENT_COLORS = {"negative": "#e34948", "neutral": "#898781", "positive": "#2a78d6"}
SENTIMENT_SCALE = alt.Scale(domain=list(LABELS), range=[SENTIMENT_COLORS[x] for x in LABELS])


def _color(legend: bool = True) -> alt.Color:
    return alt.Color("sentiment:N", scale=SENTIMENT_SCALE, title=None,
                     legend=alt.Legend(orient="top") if legend else None)


def probability_chart(probabilities: dict[str, float]) -> alt.LayerChart:
    """One bar per class with its probability written at the end."""
    data = pd.DataFrame({"sentiment": list(LABELS),
                         "probability": [probabilities[label] for label in LABELS]})
    base = alt.Chart(data).encode(
        y=alt.Y("sentiment:N", sort=list(LABELS), title=None),
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=5, grid=False), title=None),
        tooltip=["sentiment:N", alt.Tooltip("probability:Q", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(color=_color(legend=False))
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("probability:Q", format=".0%"))
    return (bars + labels).properties(height=alt.Step(30))


def word_votes_chart(votes: pd.DataFrame) -> alt.LayerChart:
    """The words that pushed hardest, coloured by the class each one pushed towards."""
    base = alt.Chart(votes).encode(
        y=alt.Y("word:N", sort=None, title=None),
        x=alt.X("strength:Q", title="push towards that sentiment", axis=alt.Axis(grid=False)),
        tooltip=["word:N", "sentiment:N", alt.Tooltip("strength:Q", format=".3f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=14).encode(color=_color())
    return bars.properties(height=alt.Step(26))


def sentiment_counts_chart(reviews: pd.DataFrame) -> alt.LayerChart:
    """How many reviews fall in each class, with the share written next to each bar."""
    counts = reviews["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    data = pd.DataFrame({"sentiment": list(LABELS), "reviews": counts.to_numpy(),
                         "share": counts.to_numpy() / max(1, counts.sum())})
    base = alt.Chart(data).encode(
        y=alt.Y("sentiment:N", sort=list(LABELS), title=None),
        x=alt.X("reviews:Q", title="reviews", axis=alt.Axis(grid=False, tickMinStep=1)),
        tooltip=["sentiment:N", "reviews:Q", alt.Tooltip("share:Q", format=".0%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(color=_color(legend=False))
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("share:Q", format=".0%"))
    return (bars + labels).properties(height=alt.Step(34))


def aspect_chart(aspects: pd.DataFrame) -> alt.Chart:
    """Mentions per aspect, split by the sentiment of the clauses that mention it."""
    data = (aspects.assign(aspect=aspects["aspect"].map(lambda k: ASPECTS_BY_KEY[k].label))
            .groupby(["aspect", "sentiment"]).size().reset_index(name="mentions"))
    data["order"] = data["sentiment"].map({label: i for i, label in enumerate(LABELS)})
    by_total = data.groupby("aspect")["mentions"].sum().sort_values(ascending=False).index
    return alt.Chart(data).mark_bar(height=18, stroke="white", strokeWidth=2).encode(
        y=alt.Y("aspect:N", sort=list(by_total), title=None),
        x=alt.X("mentions:Q", stack="zero", title="mentions",
                axis=alt.Axis(grid=False, tickMinStep=1)),
        color=_color(),
        order=alt.Order("order:Q"),
        tooltip=["aspect:N", "sentiment:N", "mentions:Q"],
    ).properties(height=alt.Step(32))
