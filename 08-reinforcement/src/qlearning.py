"""Tabular Q-learning for the dabbawala grid, the two baseline agents, and evaluation.

The Q-table has one row per state and one column per action. Q[s, a] estimates the total
future reward of taking action a in state s and acting well afterwards. After each move:

    Q[s, a] <- Q[s, a] + alpha * (reward + gamma * max(Q[s']) - Q[s, a])

alpha:   learning rate, how far one new experience moves the old estimate (0..1)
gamma:   discount factor, how much a reward one move later counts compared with one now
epsilon: exploration rate, the chance of a random move instead of the best known one; it
         starts at 1 (explore everything) and falls during training (use what was learned)
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .dabbawala_env import MOVES, DabbawalaEnv, bfs_route

# A policy maps (env, state, rng) to an action index.
Policy = Callable[[DabbawalaEnv, int, random.Random], int]


@dataclass(frozen=True)
class QConfig:
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    decay_share: float = 0.8  # epsilon reaches epsilon_end after this share of the episodes


@dataclass
class TrainingLog:
    """One value per training episode."""

    rewards: np.ndarray
    minutes: np.ndarray
    delivered: np.ndarray
    epsilons: np.ndarray = field(repr=False)


def epsilon_at(episode: int, episodes: int, config: QConfig) -> float:
    """Linear decay from epsilon_start to epsilon_end, then constant."""
    decay_episodes = max(1, int(episodes * config.decay_share))
    share = min(1.0, episode / decay_episodes)
    return config.epsilon_start + share * (config.epsilon_end - config.epsilon_start)


def best_action(q_row, rng: random.Random) -> int:
    """Index of the largest value; ties are broken at random, so an untrained row (all zeros)
    gives a random move instead of always the first action."""
    top = max(q_row)
    best = [a for a, v in enumerate(q_row) if v == top]
    return best[0] if len(best) == 1 else rng.choice(best)


def train_q_learning(
    monsoon: float, episodes: int, config: QConfig = QConfig(), seed: int = 0
) -> tuple[np.ndarray, TrainingLog]:
    """Train a Q-table with epsilon-greedy exploration. Same arguments, same result."""
    env = DabbawalaEnv(monsoon=monsoon, seed=seed)
    rng = random.Random(seed + 1)
    q = [[0.0] * env.n_actions for _ in range(env.n_states)]  # lists: faster than numpy here
    alpha, gamma = config.alpha, config.gamma
    rewards, minutes, delivered, epsilons = [], [], [], []
    for episode in range(episodes):
        epsilon = epsilon_at(episode, episodes, config)
        state, total, done, info = env.reset(), 0.0, False, {}
        while not done:
            if rng.random() < epsilon:
                action = rng.randrange(env.n_actions)
            else:
                action = best_action(q[state], rng)
            next_state, reward, done, info = env.step(action)
            target = reward if done else reward + gamma * max(q[next_state])
            q[state][action] += alpha * (target - q[state][action])
            state, total = next_state, total + reward
        rewards.append(total)
        minutes.append(env.clock)
        delivered.append(info["on_time"])
        epsilons.append(epsilon)
    log = TrainingLog(np.array(rewards), np.array(minutes), np.array(delivered),
                      np.array(epsilons))
    return np.array(q), log


# ------------------------------------------------------------------------ agents


def q_policy(q: np.ndarray) -> Policy:
    """Always take the best action according to the Q-table (no exploration)."""
    rows = q.tolist()
    return lambda env, state, rng: best_action(rows[state], rng)


def random_policy(env: DabbawalaEnv, state: int, rng: random.Random) -> int:
    return rng.randrange(env.n_actions)


def bfs_policy(env: DabbawalaEnv, avoid: str = "") -> Policy:
    """Follow the shortest route in moves. With avoid="" it ignores traffic, like a map
    without live traffic; avoid="J" treats jams as closed roads."""
    route = bfs_route(env.layout, avoid)
    next_move = {}
    for here, there in zip(route, route[1:], strict=False):
        next_move[here] = MOVES.index((there[0] - here[0], there[1] - here[1]))

    def policy(env: DabbawalaEnv, state: int, rng: random.Random) -> int:
        r, c, _ = env.decode(state)
        return next_move[(r, c)]

    return policy


# --------------------------------------------------------------------- evaluation


@dataclass
class Trip:
    minutes: int
    on_time: bool
    reward: float
    path: list[tuple[int, int]]
    events: list[str]  # what happened on each move: road, pothole, slip, jam, chai, bump
    clocks: list[int]  # minutes on the clock at each point of the path


def run_trip(env: DabbawalaEnv, policy: Policy, rng: random.Random) -> Trip:
    state, total, done, info = env.reset(), 0.0, False, {}
    path, events, clocks = [env.pos], [], [0]
    while not done:
        state, reward, done, info = env.step(policy(env, state, rng))
        total += reward
        path.append(env.pos)
        events.append(info["event"])
        clocks.append(env.clock)
    return Trip(env.clock, info["on_time"], total, path, events, clocks)


def run_trips(policy: Policy, monsoon: float, runs: int = 300, seed: int = 123) -> list[Trip]:
    env = DabbawalaEnv(monsoon=monsoon, seed=seed)
    rng = random.Random(seed + 1)
    return [run_trip(env, policy, rng) for _ in range(runs)]


def typical_trip(policy: Policy, monsoon: float, runs: int = 300, seed: int = 123) -> Trip:
    """The trip whose time is closest to the average of the same trips `evaluate()` uses, so an
    example shown next to that average is never a freak one."""
    trips = run_trips(policy, monsoon, runs, seed)
    average = np.mean([t.minutes for t in trips])
    return min(trips, key=lambda t: abs(t.minutes - average))


def evaluate(policy: Policy, monsoon: float, runs: int = 300, seed: int = 123) -> dict:
    """Average over many trips. A late trip counts with the minutes it had used when the
    deadline stopped it (the deadline itself, or a little more after a jam or a slip)."""
    trips = run_trips(policy, monsoon, runs, seed)
    minutes = np.array([t.minutes for t in trips])
    return {
        "avg_minutes": float(minutes.mean()),
        "std_minutes": float(minutes.std()),
        "on_time_pct": 100.0 * float(np.mean([t.on_time for t in trips])),
        "avg_reward": float(np.mean([t.reward for t in trips])),
    }


def greedy_route(q: np.ndarray, monsoon: float = 0.0, seed: int = 0) -> Trip:
    """One trip with the learned policy (with p = 0 there are no slips: the planned route)."""
    return run_trip(DabbawalaEnv(monsoon=monsoon, seed=seed), q_policy(q), random.Random(seed))


def value_iteration(env: DabbawalaEnv, gamma: float = 0.95, tol: float = 1e-9) -> np.ndarray:
    """Best possible Q-values, computed from the exact transition model (ignores the deadline).
    Q-learning has to discover the same numbers by trial and error."""
    model = [[env.outcomes(s, a) for a in range(env.n_actions)] for s in range(env.n_states)]
    q = np.zeros((env.n_states, env.n_actions))
    while True:
        v = q.max(axis=1)
        new = np.array([[sum(p * (r + (0.0 if end else gamma * v[s2])) for p, s2, r, end in out)
                         for out in row] for row in model])
        if np.abs(new - q).max() < tol:
            return new
        q = new


def save_q_tables(path, trained: dict[float, tuple[np.ndarray, TrainingLog]]) -> None:
    """Save {monsoon p: (Q-table, training log)} to one .npz file."""
    arrays = {}
    for p, (q, log) in trained.items():
        key = f"{p:.2f}"
        arrays.update({f"q_{key}": q, f"rewards_{key}": log.rewards,
                       f"minutes_{key}": log.minutes, f"delivered_{key}": log.delivered,
                       f"epsilons_{key}": log.epsilons})
    np.savez_compressed(path, **arrays)


def load_q_tables(path) -> dict[float, tuple[np.ndarray, TrainingLog]]:
    with np.load(path) as data:
        keys = sorted(name[2:] for name in data.files if name.startswith("q_"))
        return {float(k): (data[f"q_{k}"], TrainingLog(
            data[f"rewards_{k}"], data[f"minutes_{k}"], data[f"delivered_{k}"],
            data[f"epsilons_{k}"])) for k in keys}


def running_mean(values, window: int = 50) -> np.ndarray:
    """Mean of the last `window` values at each point (shorter at the start)."""
    values = np.asarray(values, dtype=float)
    sums = np.cumsum(np.insert(values, 0, 0.0))
    idx = np.arange(1, len(values) + 1)
    lo = np.maximum(0, idx - window)
    return (sums[idx] - sums[lo]) / (idx - lo)
