"""Discretised Q-learning for Gymnasium's CartPole-v1 (ML-For-Beginners lesson 8.2).

CartPole's state is four real numbers (cart position, cart velocity, pole angle, pole angular
velocity). A Q-table needs a finite list of states, so each number is cut into bins and the
state becomes a tuple of bin numbers.
"""

from __future__ import annotations

import random
from collections import defaultdict

import gymnasium as gym
import numpy as np

# The lesson's first discretisation: divide by a step size and truncate to an integer.
LESSON_STEPS = np.array([0.25, 0.25, 0.01, 0.1])


def lesson_discretise(obs) -> tuple[int, ...]:
    return tuple(int(v) for v in (np.asarray(obs) / LESSON_STEPS))


class BinDiscretiser:
    """Equal-width bins between low and high per observation; values outside go to the end
    bins. One bin for a variable means "ignore it"."""

    def __init__(self, bins=(1, 1, 6, 12), low=(-2.4, -3.0, -0.21, -3.5),
                 high=(2.4, 3.0, 0.21, 3.5)):
        self.bins = tuple(bins)
        self.edges = [np.linspace(lo, hi, n + 1)[1:-1] for n, lo, hi in zip(bins, low, high,
                                                                              strict=True)]

    def __call__(self, obs) -> tuple[int, ...]:
        return tuple(int(np.digitize(v, e)) for v, e in zip(obs, self.edges, strict=True))


def linear_decay(episode: int, episodes: int, start: float, end: float, share: float) -> float:
    span = max(1, int(episodes * share))
    return start + min(1.0, episode / span) * (end - start)


def train_cartpole(discretise, episodes: int = 500, alpha: float = 0.1, gamma: float = 0.99,
                   epsilon_start: float = 1.0, epsilon_end: float = 0.01,
                   decay_share: float = 0.6, seed: int = 0):
    """Epsilon-greedy Q-learning. Returns (Q-table as a dict state -> 2 values, list of the
    total reward of every episode). The reward is +1 per step the pole stays up (max 500)."""
    env = gym.make("CartPole-v1")
    rng = random.Random(seed)
    q = defaultdict(lambda: np.zeros(2))
    totals = []
    for episode in range(episodes):
        epsilon = linear_decay(episode, episodes, epsilon_start, epsilon_end, decay_share)
        obs, _ = env.reset(seed=seed + episode)
        state, total, done = discretise(obs), 0.0, False
        while not done:
            if rng.random() < epsilon:
                action = rng.randrange(2)
            else:
                action = int(np.argmax(q[state]))
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = discretise(obs)
            # A fallen pole ends the future; a run stopped at 500 steps does not.
            target = reward if terminated else reward + gamma * q[next_state].max()
            q[state][action] += alpha * (target - q[state][action])
            state, total, done = next_state, total + reward, terminated or truncated
        totals.append(total)
    env.close()
    return dict(q), totals


def evaluate_cartpole(q: dict, discretise, episodes: int = 100, seed: int = 10_000) -> np.ndarray:
    """Total reward of `episodes` greedy runs (no exploration). Unseen states push left."""
    env = gym.make("CartPole-v1")
    totals = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            values = q.get(discretise(obs))
            action = 0 if values is None else int(np.argmax(values))
            obs, reward, terminated, truncated, _ = env.step(action)
            total, done = total + reward, terminated or truncated
        totals.append(total)
    env.close()
    return np.array(totals)
