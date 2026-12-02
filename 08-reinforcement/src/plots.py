"""Matplotlib drawings of the dabbawala map for the notebooks (the app uses src/views.py)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .dabbawala_env import BUILDING, CHAI, JAM, MOVES, OFFICE, POTHOLE, START

TILE_STYLE = {  # tile: (colour, label)
    BUILDING: ("#2B2B2B", ""),
    JAM: ("#E4DFD0", "J"),
    POTHOLE: ("#9DC3E6", "P"),
    CHAI: ("#C8A27A", "C"),
    START: ("#E4DFD0", "S"),
    OFFICE: ("#E4DFD0", "O"),
}
LABEL_COLOUR = {"J": "#C0392B", "P": "#1F4E79", "C": "#5B3A1A", "S": "#161616", "O": "#161616"}


def draw_map(layout, ax=None, path=None, q: np.ndarray | None = None, had_chai: bool = False,
             title: str = ""):
    """Tiles as coloured squares with letters (J jam, P pothole, C chai, S start, O office),
    an optional route in taxi yellow, and optional policy arrows from a Q-table."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    rows, cols = len(layout), len(layout[0])
    for r in range(rows):
        for c in range(cols):
            colour, label = TILE_STYLE.get(layout[r][c], ("#E4DFD0", ""))
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=colour, edgecolor="white", lw=1))
            if label:
                ax.text(c + 0.5, r + 0.55, label, ha="center", va="center", fontsize=10,
                        fontweight="bold", color=LABEL_COLOUR[label])
            elif q is not None and layout[r][c] != BUILDING:
                state = (r * cols + c) * 2 + int(had_chai)
                dr, dc = MOVES[int(np.argmax(q[state]))]
                ax.arrow(c + 0.5 - 0.2 * dc, r + 0.5 - 0.2 * dr, 0.3 * dc, 0.3 * dr,
                         head_width=0.18, head_length=0.12, color="#555555",
                         length_includes_head=True)
    if path:
        ys, xs = zip(*[(r + 0.5, c + 0.5) for r, c in path], strict=True)
        ax.plot(xs, ys, color="#FFC800", lw=4, alpha=0.9, solid_capstyle="round")
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return ax
