"""Dabbawala Q: a 10x10 toy map of south Mumbai streets for tabular Q-learning.

A dabbawala picks up a tiffin (dabba) at Churchgate station and has to hand it over at an
office before lunch. Every move takes time on the clock, and the agent's reward is minus the
minutes it spent, plus a bonus for delivering and a penalty for missing the deadline.

Tiles (one character each in the layout strings):

    .  road               1 minute per move
    #  building           cannot be entered; bumping into one wastes a minute
    J  traffic jam        1 + JAM_DELAY minutes to get through
    P  monsoon pothole    with probability p (the monsoon intensity) the dabbawala slips
                          and loses SLIP_DELAY extra minutes
    C  chai tapri         a small bonus the first time per trip
    S  Churchgate station start
    O  office             goal

The state is the dabbawala's cell plus one bit: has he had his chai yet on this trip? Without
that bit a repeatable chai bonus would teach the agent to walk in circles around the tapri.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

ROAD, BUILDING, JAM, POTHOLE, CHAI, START, OFFICE = ".", "#", "J", "P", "C", "S", "O"

TILE_NAMES = {
    ROAD: "road",
    BUILDING: "building",
    JAM: "traffic jam",
    POTHOLE: "monsoon pothole",
    CHAI: "chai tapri",
    START: "Churchgate station",
    OFFICE: "office",
}
TILE_EMOJI = {
    ROAD: "",
    BUILDING: "🏬",
    JAM: "🚦",
    POTHOLE: "🌧️",
    CHAI: "☕",
    START: "🚉",
    OFFICE: "🏢",
}
DABBA = "🍱"

ACTIONS = ("up", "down", "left", "right")
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
ARROWS = ("↑", "↓", "←", "→")

# Row 0 is the top edge. Three ways lead from Churchgate station (left) to the office (right):
#   main road (row 5):     9 moves, the shortest, but three traffic jams
#   pothole lane (row 8): 15 moves, four potholes and a chai tapri on the way
#   sea-face road (row 0): 19 moves, the longest, always clear
# A cross street (column 5) links the three; every route that uses it is slower than one of
# the three above, so it mostly adds choices the agent has to learn to ignore.
MUMBAI_MAP = (
    "..........",
    ".####.###.",
    ".####.###.",
    ".####.###.",
    ".####.###.",
    "S.JJ...J.O",
    ".####.###.",
    ".####.###.",
    "..P.PCP.P.",
    "##########",
)


@dataclass(frozen=True)
class Rewards:
    """Reward and clock settings. Reward = -(minutes used) + bonuses - penalties."""

    jam_delay: int = 9  # extra minutes stuck in a traffic jam
    slip_delay: int = 8  # extra minutes after slipping in a pothole
    chai_bonus: float = 2.0  # first cutting chai of the trip
    delivered: float = 20.0  # dabba handed over on time
    late: float = -20.0  # deadline missed (or delivered after it)
    deadline: int = 60  # minutes on the clock: the episode step limit


REWARDS = Rewards()


def reward_table(rewards: Rewards = REWARDS) -> list[dict[str, str]]:
    """The reward rules as rows (event, minutes, reward), for the notebook, README and app."""
    r = rewards
    return [
        {"event": "Move onto a road, station or office tile", "minutes": "1", "reward": "-1"},
        {"event": "Bump into a building or the map edge (stay put)", "minutes": "1",
         "reward": "-1"},
        {"event": "🚦 Drive into a traffic jam", "minutes": f"1 + {r.jam_delay}",
         "reward": f"-{1 + r.jam_delay}"},
        {"event": "🌧️ Pothole, no slip (probability 1 - p)", "minutes": "1", "reward": "-1"},
        {"event": "🌧️ Pothole, slip (probability p)", "minutes": f"1 + {r.slip_delay}",
         "reward": f"-{1 + r.slip_delay}"},
        {"event": "☕ Chai tapri, first visit of the trip", "minutes": "1",
         "reward": f"-1 + {r.chai_bonus:g}"},
        {"event": f"🏢 Reach the office within {r.deadline} minutes", "minutes": "-",
         "reward": f"+{r.delivered:g} (ends the trip)"},
        {"event": f"⏰ Clock reaches {r.deadline} minutes before delivery", "minutes": "-",
         "reward": f"{r.late:g} (ends the trip)"},
    ]


def find_tile(layout: tuple[str, ...], tile: str) -> tuple[int, int]:
    for r, row in enumerate(layout):
        c = row.find(tile)
        if c >= 0:
            return r, c
    raise ValueError(f"tile {tile!r} not in the layout")


def tiles_of(layout: tuple[str, ...], tile: str) -> list[tuple[int, int]]:
    return [(r, c) for r, row in enumerate(layout) for c, ch in enumerate(row) if ch == tile]


class DabbawalaEnv:
    """The grid world. `step()` follows the usual reset/step pattern of RL environments."""

    def __init__(
        self,
        monsoon: float = 0.1,
        layout: tuple[str, ...] = MUMBAI_MAP,
        rewards: Rewards = REWARDS,
        seed: int | None = None,
    ):
        if not 0.0 <= monsoon <= 1.0:
            raise ValueError("monsoon intensity p must be between 0 and 1")
        if len({len(row) for row in layout}) != 1:
            raise ValueError("every row of the layout must have the same length")
        self.monsoon = monsoon
        self.layout = layout
        self.rewards = rewards
        self.rows, self.cols = len(layout), len(layout[0])
        self.start = find_tile(layout, START)
        self.office = find_tile(layout, OFFICE)
        self.rng = random.Random(seed)
        self.reset()

    # ----------------------------------------------------------------- states

    @property
    def n_states(self) -> int:
        return self.rows * self.cols * 2

    @property
    def n_actions(self) -> int:
        return len(ACTIONS)

    def encode(self, pos: tuple[int, int], had_chai: bool) -> int:
        return (pos[0] * self.cols + pos[1]) * 2 + int(had_chai)

    def decode(self, state: int) -> tuple[int, int, bool]:
        cell, had_chai = divmod(state, 2)
        r, c = divmod(cell, self.cols)
        return r, c, bool(had_chai)

    def tile(self, pos: tuple[int, int]) -> str:
        return self.layout[pos[0]][pos[1]]

    def walkable(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols and self.layout[r][c] != BUILDING

    @property
    def state(self) -> int:
        return self.encode(self.pos, self.had_chai)

    # ------------------------------------------------------------- simulation

    def reset(self) -> int:
        self.pos = self.start
        self.had_chai = False
        self.clock = 0
        self.done = False
        return self.state

    def _move(self, pos: tuple[int, int], had_chai: bool, action: int, slipped: bool):
        """One move without randomness: (new_pos, had_chai, minutes, reward, event)."""
        dr, dc = MOVES[action]
        target = (pos[0] + dr, pos[1] + dc)
        if not self.walkable(target):
            return pos, had_chai, 1, -1.0, "bump"
        tile = self.tile(target)
        if tile == JAM:
            minutes = 1 + self.rewards.jam_delay
            return target, had_chai, minutes, -float(minutes), "jam"
        if tile == POTHOLE and slipped:
            minutes = 1 + self.rewards.slip_delay
            return target, had_chai, minutes, -float(minutes), "slip"
        if tile == CHAI and not had_chai:
            return target, True, 1, -1.0 + self.rewards.chai_bonus, "chai"
        return target, had_chai, 1, -1.0, "pothole" if tile == POTHOLE else "road"

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """Take one action. Returns (next_state, reward, done, info)."""
        if self.done:
            raise RuntimeError("the trip is over: call reset() first")
        slipped = self.rng.random() < self.monsoon
        self.pos, self.had_chai, minutes, reward, event = self._move(
            self.pos, self.had_chai, action, slipped
        )
        self.clock += minutes
        on_time = self.clock <= self.rewards.deadline
        if self.pos == self.office:
            reward += self.rewards.delivered if on_time else self.rewards.late
            self.done = True
        elif self.clock >= self.rewards.deadline:
            reward += self.rewards.late
            self.done = True
        delivered = self.pos == self.office
        info = {"event": event, "minutes": minutes, "clock": self.clock,
                "delivered": delivered, "on_time": delivered and on_time}
        return self.state, reward, self.done, info

    def outcomes(self, state: int, action: int) -> list[tuple[float, int, float, bool]]:
        """Exact transition model, ignoring the deadline: [(probability, next_state, reward,
        terminal)]. Q-learning never sees this; value iteration uses it to find the true best
        route, which tells us how close the learned policy gets."""
        r, c, had_chai = self.decode(state)
        if (r, c) == self.office:
            return [(1.0, state, 0.0, True)]
        dr, dc = MOVES[action]
        target = (r + dr, c + dc)
        slips = self.walkable(target) and self.tile(target) == POTHOLE
        branches = [(self.monsoon, True), (1 - self.monsoon, False)] if slips else [(1.0, False)]
        result = []
        for prob, slipped in branches:
            if prob == 0:
                continue
            pos, chai, _, reward, _ = self._move((r, c), had_chai, action, slipped)
            terminal = pos == self.office
            if terminal:
                reward += self.rewards.delivered
            result.append((prob, self.encode(pos, chai), reward, terminal))
        return result


ROUTE_ROWS = {5: "main road", 8: "pothole lane", 0: "sea-face road"}


def route_name(path: list[tuple[int, int]]) -> str:
    """Name a path on MUMBAI_MAP by the corridor row it spends the most cells in."""
    counts = {row: sum(r == row for r, _ in path) for row in ROUTE_ROWS}
    row = max(counts, key=counts.get)
    return ROUTE_ROWS[row] if counts[row] >= 6 else "mixed route"


def bfs_route(layout: tuple[str, ...] = MUMBAI_MAP, avoid: str = "") -> list[tuple[int, int]]:
    """Shortest route in number of moves from the station to the office, like a map app that
    knows the streets but not the traffic. Tiles in `avoid` (e.g. "J") are treated as closed."""
    start, goal = find_tile(layout, START), find_tile(layout, OFFICE)
    rows, cols = len(layout), len(layout[0])
    previous = {start: None}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        if pos == goal:
            break
        for dr, dc in MOVES:
            nxt = (pos[0] + dr, pos[1] + dc)
            if (0 <= nxt[0] < rows and 0 <= nxt[1] < cols and nxt not in previous
                    and layout[nxt[0]][nxt[1]] not in BUILDING + avoid):
                previous[nxt] = pos
                queue.append(nxt)
    if goal not in previous:
        raise ValueError("the office cannot be reached")
    route = [goal]
    while previous[route[-1]] is not None:
        route.append(previous[route[-1]])
    return route[::-1]
