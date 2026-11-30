"""Interactive plotly charts for the app: the PCA mood map and the mood-by-era trend.

Colours follow the mood order in `src.moods.MOODS`, so a mood has the same colour in every chart.
Each mood also has its own marker shape, so the map can be read without telling colours apart.
"""

import pandas as pd
import plotly.graph_objects as go

from src.moods import MOOD_NAMES, MOODS_BY_NAME

SYMBOLS = dict(zip(MOOD_NAMES, ["circle", "square", "diamond", "triangle-up", "triangle-down"],
                   strict=True))
# Text on a coloured bar: white on the two darker fills, near-black on the three light ones.
LABEL_INK = dict(zip(MOOD_NAMES, ["#ffffff", "#ffffff", "#1a1a19", "#1a1a19", "#1a1a19"],
                     strict=True))


def mood_map(songs: pd.DataFrame, colors: list[str], highlight: int | None = None,
             star_color: str = "#D4A017") -> go.Figure:
    """Scatter of every song on the two PCA axes (`pc1`, `pc2`), one trace per mood.

    `highlight` is the index of a song to mark with a star.
    """
    fig = go.Figure()
    for mood, color in zip(MOOD_NAMES, colors, strict=False):
        subset = songs[songs["mood"] == mood]
        fig.add_trace(go.Scatter(
            x=subset["pc1"], y=subset["pc2"], mode="markers",
            name=f"{MOODS_BY_NAME[mood].icon} {mood}",
            marker={"color": color, "symbol": SYMBOLS[mood], "size": 10, "opacity": 0.9,
                    "line": {"width": 1, "color": "rgba(255, 255, 255, 0.85)"}},
            customdata=subset[["name", "album", "year"]].to_numpy(),
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]} (%{customdata[2]})"
                           f"<br>{mood}<extra></extra>"),
        ))
    if highlight is not None:
        song = songs.loc[highlight]
        fig.add_trace(go.Scatter(
            x=[song["pc1"]], y=[song["pc2"]], mode="markers", name="Selected song",
            marker={"symbol": "star", "size": 20, "color": star_color,
                    "line": {"width": 1.5, "color": "#4A0D1A"}},
            hovertemplate=f"<b>{song['name']}</b><br>selected song<extra></extra>",
        ))
    fig.update_layout(
        height=500, margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="PC1: happier, more danceable →",
        yaxis_title="PC2: more energy, less acoustic →",
        legend={"orientation": "h", "yanchor": "top", "y": -0.16, "x": 0},
    )
    return fig


def era_trend(shares: pd.DataFrame, colors: list[str], surface: str = "#ffffff") -> go.Figure:
    """100% stacked bars: the share of each mood among the songs of each era.

    `shares` comes from `src.moods.mood_share_by_era` (a `songs` column, then one column per
    mood). `surface` is the page background, used for the thin gaps between segments.
    """
    labels = [f"{era} · {count} songs" for era, count in shares["songs"].items()]
    fig = go.Figure()
    for mood, color in zip(MOOD_NAMES, colors, strict=False):
        if mood not in shares.columns:
            continue
        values = shares[mood].to_numpy()
        fig.add_trace(go.Bar(
            y=labels, x=values, name=mood, orientation="h",
            marker={"color": color, "line": {"color": surface, "width": 2}},
            text=[f"{v:.0%}" if v >= 0.12 else "" for v in values],
            textposition="inside", insidetextanchor="middle",
            textfont={"color": LABEL_INK[mood], "size": 12},
            hovertemplate=f"{mood}<br>%{{y}}: %{{x:.0%}}<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack", height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis={"tickformat": ".0%", "range": [0, 1]},
        yaxis={"autorange": "reversed"},
        # Stacked bars list their legend bottom-up by default; keep the mood order instead.
        legend={"orientation": "h", "traceorder": "normal", "yanchor": "top", "y": -0.2, "x": 0},
    )
    return fig
