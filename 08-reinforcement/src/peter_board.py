"""Peter and the wolf: the grid world of ML-For-Beginners lesson 8.1, written from scratch.

Same rules as the lesson's board (lakes, trees, one wolf, apples, Peter), drawn with
matplotlib shapes instead of images. Positions are (x, y): x is the column, y the row, with
y = 0 at the top, like the lesson.
"""

from __future__ import annotations

from enum import IntEnum

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


class Cell(IntEnum):
    EMPTY = 0
    WATER = 1
    WOLF = 2
    TREE = 3
    APPLE = 4


# Lesson order: U, D, L, R as (dx, dy).
ACTIONS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}

_COLOURS = {Cell.EMPTY: "#FFFFFF", Cell.WATER: "#4A90D9", Cell.TREE: "#5BAA4A"}


class PeterBoard:
    def __init__(self, width: int = 8, height: int = 8, seed: int = 13, lakes: int = 3,
                 lake_size: int = 5, trees: int = 5, wolves: int = 1, apples: int = 3):
        self.width, self.height = width, height
        self.matrix = np.full((width, height), int(Cell.EMPTY))
        rng = np.random.default_rng(seed)
        for _ in range(lakes):  # each lake is a short random walk of water cells
            x, y = rng.integers(width), rng.integers(height)
            for _ in range(lake_size):
                self.matrix[x, y] = Cell.WATER
                x = int(np.clip(x + rng.integers(-1, 2), 0, width - 1))
                y = int(np.clip(y + rng.integers(-1, 2), 0, height - 1))
        for cell, count in ((Cell.TREE, trees), (Cell.WOLF, wolves), (Cell.APPLE, apples)):
            for _ in range(count):
                x, y = self._random_empty(rng)
                self.matrix[x, y] = cell
        self.peter = self._random_empty(rng)

    def _random_empty(self, rng: np.random.Generator) -> tuple[int, int]:
        empty = np.argwhere(self.matrix == Cell.EMPTY)
        x, y = empty[rng.integers(len(empty))]
        return int(x), int(y)

    def random_start(self, rng: np.random.Generator) -> tuple[int, int]:
        self.peter = self._random_empty(rng)
        return self.peter

    def is_valid(self, pos: tuple[int, int]) -> bool:
        return 0 <= pos[0] < self.width and 0 <= pos[1] < self.height

    def at(self, pos: tuple[int, int] | None = None) -> Cell:
        x, y = self.peter if pos is None else pos
        return Cell(self.matrix[x, y])

    def plot(self, ax=None, q: np.ndarray | None = None, path=None, title: str = ""):
        """Draw the board; with a Q-table (width x height x 4), add an arrow for the best action
        in every empty cell; with a path (list of positions), draw Peter's walk."""
        if ax is None:
            _, ax = plt.subplots(figsize=(4.2, 4.2))
        for x in range(self.width):
            for y in range(self.height):
                cell = Cell(self.matrix[x, y])
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=_COLOURS.get(cell, "#FFFFFF"),
                                       edgecolor="#BBBBBB", linewidth=0.8))
                if cell == Cell.WOLF:
                    ax.add_patch(Circle((x + 0.5, y + 0.5), 0.35, color="#444444"))
                    ax.text(x + 0.5, y + 0.53, "W", ha="center", va="center", color="white",
                            fontweight="bold")
                elif cell == Cell.APPLE:
                    ax.add_patch(Circle((x + 0.5, y + 0.5), 0.3, color="#D62728"))
                elif cell == Cell.EMPTY and q is not None:
                    dx, dy = list(ACTIONS.values())[int(np.argmax(q[x, y]))]
                    ax.arrow(x + 0.5 - 0.25 * dx, y + 0.5 - 0.25 * dy, 0.35 * dx, 0.35 * dy,
                             head_width=0.18, head_length=0.15, color="#333333",
                             length_includes_head=True)
        if path:
            xs, ys = zip(*[(px + 0.5, py + 0.5) for px, py in path], strict=True)
            ax.plot(xs, ys, color="#FF8C00", linewidth=2.5, alpha=0.8)
        px, py = path[0] if path else self.peter
        ax.add_patch(Circle((px + 0.5, py + 0.5), 0.3, color="#FF8C00"))
        ax.text(px + 0.5, py + 0.53, "P", ha="center", va="center", color="white",
                fontweight="bold")
        ax.set_xlim(0, self.width)
        ax.set_ylim(self.height, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title)
        return ax
