"""What app.py shows: the emoji map as HTML, and Altair charts for Q-values and learning."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from .dabbawala_env import (
    ACTIONS,
    ARROWS,
    BUILDING,
    DABBA,
    OFFICE,
    TILE_EMOJI,
    TILE_NAMES,
    DabbawalaEnv,
)
from .qlearning import TrainingLog, running_mean

TAXI_YELLOW = "#FFC800"
INK = "#161616"
ROAD_GREY = "#E4DFD0"
BUILDING_GREY = "#2B2B2B"


def grid_html(layout: tuple[str, ...], path=(), upto: int | None = None) -> str:
    """The map as a CSS grid of emoji tiles. Cells of `path` (up to index `upto`) are taxi
    yellow, and the dabba 🍱 sits on the last one."""
    shown = list(path if upto is None else path[: upto + 1])
    on_route, agent = set(shown), (shown[-1] if shown else None)
    cells = []
    for r, row in enumerate(layout):
        for c, tile in enumerate(row):
            if tile == BUILDING:
                bg = BUILDING_GREY
            else:
                bg = TAXI_YELLOW if (r, c) in on_route else ROAD_GREY
            icon = TILE_EMOJI[tile]
            if (r, c) == agent:  # on the station or the office the dabba is a small badge
                icon = (f'{icon}<span style="position:absolute;right:1px;bottom:0;'
                        f'font-size:0.6em">{DABBA}</span>') if icon else DABBA
            cells.append(
                f'<div title="{TILE_NAMES[tile]}" style="background:{bg};aspect-ratio:1;'
                "position:relative;"
                "display:flex;align-items:center;justify-content:center;border-radius:5px;"
                f'font-size:clamp(0.8rem,3.2vw,1.45rem)">{icon}</div>'
            )
    cols = len(layout[0])
    return (
        f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:3px;'
        f'max-width:460px;margin:0 auto;padding:6px;background:{INK};border-radius:10px">'
        + "".join(cells)
        + "</div>"
    )


def q_frame(env: DabbawalaEnv, q: np.ndarray, had_chai: bool) -> pd.DataFrame:
    """One row per walkable cell: best Q-value, best action and its arrow."""
    rows = []
    for r in range(env.rows):
        for c in range(env.cols):
            tile = env.layout[r][c]
            if tile == BUILDING:
                continue
            values = q[env.encode((r, c), had_chai)]
            best = int(np.argmax(values))
            rows.append({
                "row": r, "col": c, "tile": TILE_NAMES[tile], "icon": TILE_EMOJI[tile],
                "best value": round(float(values.max()), 2),
                "best move": "deliver" if tile == OFFICE else ACTIONS[best],
                "arrow": "" if tile == OFFICE else ARROWS[best],
            })
    return pd.DataFrame(rows)


def q_heatmap(env: DabbawalaEnv, q: np.ndarray, had_chai: bool = False) -> alt.Chart:
    """Heatmap of the best Q-value per cell with the policy's arrow on top. Higher (yellow)
    means "closer to a quick delivery"; buildings are left blank."""
    data = q_frame(env, q, had_chai)
    cell = 40
    x = alt.X("col:O", axis=None, scale=alt.Scale(domain=list(range(env.cols))))
    y = alt.Y("row:O", axis=None, scale=alt.Scale(domain=list(range(env.rows))))
    base = alt.Chart(data).encode(x=x, y=y)
    tooltip = ["tile", "best move", "best value"]
    heat = base.mark_rect(cornerRadius=4, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color("best value:Q", title="best Q-value",
                        scale=alt.Scale(range=[BUILDING_GREY, "#8A6D00", TAXI_YELLOW])),
        tooltip=tooltip,
    )
    arrows = base.mark_text(fontSize=20, fontWeight="bold").encode(
        text="arrow:N",
        color=alt.condition(alt.datum["best value"] > float(data["best value"].median()),
                            alt.value(INK), alt.value("white")),
        tooltip=tooltip,
    )
    icons = base.mark_text(fontSize=11, dx=-11, dy=-11).encode(text="icon:N")
    office = base.transform_filter(alt.datum.tile == TILE_NAMES[OFFICE]).mark_text(
        fontSize=22).encode(text="icon:N")
    return (heat + arrows + icons + office).properties(
        width=cell * env.cols, height=cell * env.rows
    ).configure_view(strokeWidth=0)


def learning_frame(log: TrainingLog, window: int = 50) -> pd.DataFrame:
    return pd.DataFrame({
        "episode": np.arange(1, len(log.rewards) + 1),
        "minutes": log.minutes,
        "reward": log.rewards,
        f"minutes, mean of {window}": running_mean(log.minutes, window),
        f"reward, mean of {window}": running_mean(log.rewards, window),
    })


def learning_curve(log: TrainingLog, column: str, window: int = 50,
                   deadline: int | None = None) -> alt.Chart:
    """Raw value per episode (faint) and its running mean (bold)."""
    data = learning_frame(log, window)
    smooth = f"{column}, mean of {window}"
    x = alt.X("episode:Q", title="training episode (trip)")
    raw = alt.Chart(data).mark_line(color="#B9B2A0", strokeWidth=1).encode(
        x=x, y=alt.Y(f"{column}:Q", title=f"{column} per trip"))
    mean = alt.Chart(data).mark_line(color=INK, strokeWidth=2.5).encode(
        x=x, y=f"{smooth}:Q", tooltip=["episode", alt.Tooltip(smooth, format=".1f")])
    layers = [raw, mean]
    if deadline is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [deadline]})).mark_rule(
            color="#C0392B", strokeDash=[5, 4]).encode(y="y:Q"))
    return alt.layer(*layers).properties(height=260)


def agents_chart(results: pd.DataFrame, deadline: int) -> alt.Chart:
    """Average delivery time per agent; the dashed line is the deadline."""
    colours = alt.condition(alt.datum.agent == "Q-learning", alt.value(TAXI_YELLOW),
                            alt.value("#6B6B6B"))
    bars = alt.Chart(results).mark_bar(cornerRadiusEnd=4, stroke=INK, strokeWidth=1).encode(
        y=alt.Y("agent:N", sort=None, title=None),
        x=alt.X("avg minutes:Q", title="average delivery time (minutes)"),
        color=colours,
        tooltip=["agent", alt.Tooltip("avg minutes:Q", format=".1f"),
                 alt.Tooltip("on time %:Q", format=".0f")],
    )
    labels = bars.mark_text(align="left", dx=4, color=INK).encode(
        text=alt.Text("avg minutes:Q", format=".1f"), color=alt.value(INK))
    rule = alt.Chart(pd.DataFrame({"x": [deadline]})).mark_rule(
        color="#C0392B", strokeDash=[5, 4]).encode(x="x:Q")
    return (bars + labels + rule).properties(height=200)
