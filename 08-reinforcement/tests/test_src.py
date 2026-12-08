"""Unit tests for src/: the dabbawala environment, Q-learning, the baselines, the Peter and
wolf board and the CartPole helpers.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 08-reinforcement/tests/test_src.py

Everything runs from committed files; no network.
"""

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.cartpole import BinDiscretiser, lesson_discretise  # noqa: E402
from src.dabbawala_env import (  # noqa: E402
    CHAI,
    JAM,
    MUMBAI_MAP,
    POTHOLE,
    REWARDS,
    DabbawalaEnv,
    bfs_route,
    reward_table,
    route_name,
)
from src.peter_board import Cell, PeterBoard  # noqa: E402
from src.qlearning import (  # noqa: E402
    QConfig,
    bfs_policy,
    epsilon_at,
    evaluate,
    greedy_route,
    load_q_tables,
    q_policy,
    random_policy,
    running_mean,
    save_q_tables,
    train_q_learning,
    typical_trip,
    value_iteration,
)

MODELS_DIR = MODULE_DIR / "models"
UP, DOWN, LEFT, RIGHT = range(4)


# ------------------------------------------------------------------ environment


def test_map_has_three_routes_with_jams_and_potholes():
    assert len(MUMBAI_MAP) == 10 and {len(row) for row in MUMBAI_MAP} == {10}
    shortest = bfs_route()
    assert len(shortest) - 1 == 9
    assert [MUMBAI_MAP[r][c] for r, c in shortest].count(JAM) == 3
    no_jams = [MUMBAI_MAP[r][c] for r, c in bfs_route(avoid=JAM)]
    assert len(no_jams) - 1 == 15 and no_jams.count(POTHOLE) == 4 and CHAI in no_jams
    assert route_name(shortest) == "main road"
    assert route_name(bfs_route(avoid=JAM)) == "pothole lane"


def test_moves_cost_minutes_as_in_the_reward_table():
    env = DabbawalaEnv(monsoon=0.0)
    state, reward, done, info = env.step(LEFT)  # off the map: stay put
    assert (env.pos, reward, info["event"], env.clock) == (env.start, -1.0, "bump", 1)
    env.step(RIGHT)
    _, reward, _, info = env.step(RIGHT)  # (5, 2) is a jam
    assert (reward, info["minutes"], info["event"]) == (-1.0 - REWARDS.jam_delay,
                                                        1 + REWARDS.jam_delay, "jam")
    assert "-10" in {row["reward"] for row in reward_table()}
    assert env.decode(state) == (5, 0, False)


def test_potholes_slip_with_probability_p_and_chai_counts_once():
    for monsoon, event, reward in ((1.0, "slip", -1.0 - REWARDS.slip_delay),
                                   (0.0, "pothole", -1.0)):
        env = DabbawalaEnv(monsoon=monsoon)
        for action in (DOWN, DOWN, DOWN, RIGHT):
            env.step(action)
        _, r, _, info = env.step(RIGHT)  # (8, 2) is a pothole
        assert (info["event"], r) == (event, reward)
    env = DabbawalaEnv(monsoon=0.0)
    for action in (DOWN, DOWN, DOWN, RIGHT, RIGHT, RIGHT, RIGHT):
        env.step(action)
    _, r, _, info = env.step(RIGHT)  # (8, 5) is the chai tapri
    assert (info["event"], r, env.had_chai) == ("chai", -1.0 + REWARDS.chai_bonus, True)
    env.step(LEFT)
    _, r, _, info = env.step(RIGHT)
    assert (info["event"], r) == ("road", -1.0)


def test_deadline_ends_the_trip_with_a_penalty():
    env = DabbawalaEnv(monsoon=0.0)
    done, steps = False, 0
    while not done:
        _, reward, done, info = env.step(LEFT)
        steps += 1
    assert steps == REWARDS.deadline and not info["on_time"]
    assert reward == -1.0 + REWARDS.late


def test_bfs_route_delivers_in_36_minutes():
    result = evaluate(bfs_policy(DabbawalaEnv()), monsoon=0.3, runs=20)
    assert result["avg_minutes"] == 36 and result["on_time_pct"] == 100
    assert result["avg_reward"] == -36 + REWARDS.delivered


def test_transition_model_is_a_probability_distribution():
    env = DabbawalaEnv(monsoon=0.3)
    for state in range(env.n_states):
        for action in range(env.n_actions):
            assert abs(sum(p for p, *_ in env.outcomes(state, action)) - 1) < 1e-12


# -------------------------------------------------------------------- learning


def test_epsilon_decays_linearly_then_stays():
    config = QConfig()
    assert epsilon_at(0, 1000, config) == 1.0
    assert abs(epsilon_at(400, 1000, config) - 0.525) < 1e-12
    assert epsilon_at(800, 1000, config) == epsilon_at(999, 1000, config)
    assert abs(epsilon_at(999, 1000, config) - 0.05) < 1e-12


def test_q_learning_finds_the_best_route_at_each_monsoon_level():
    expected = {0.0: ("pothole lane", 15.0), 0.3: ("sea-face road", 19.0)}
    for monsoon, (name, minutes) in expected.items():
        q, log = train_q_learning(monsoon, 2000, seed=0)
        best = greedy_route(value_iteration(DabbawalaEnv(monsoon=monsoon)))
        assert route_name(greedy_route(q).path) == route_name(best.path) == name
        assert evaluate(q_policy(q), monsoon, runs=50)["avg_minutes"] == minutes
        assert log.minutes[-100:].mean() < log.minutes[:100].mean() / 2


def test_random_agent_is_mostly_late():
    result = evaluate(random_policy, 0.1, runs=100)
    assert result["on_time_pct"] < 10 and result["avg_minutes"] >= 55


def test_saved_q_tables_match_a_fresh_training_run():
    saved = load_q_tables(MODELS_DIR / "q_tables.npz")
    card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))
    assert sorted(saved) == [0.0, 0.1, 0.3]
    for monsoon, (q, log) in saved.items():
        fresh, fresh_log = train_q_learning(monsoon, card["episodes"], seed=card["seed"])
        assert np.array_equal(q, fresh) and np.array_equal(log.minutes, fresh_log.minutes)
        assert card["routes"][f"{monsoon:.2f}"] == route_name(greedy_route(q).path)


def test_typical_trip_is_the_one_closest_to_the_average():
    policy = q_policy(load_q_tables(MODELS_DIR / "q_tables.npz")[0.1][0])
    average = evaluate(policy, 0.1)["avg_minutes"]
    # Trips on the pothole lane take 15 minutes plus 8 per slip; the average is about 18.
    assert 17 < average < 19 and typical_trip(policy, 0.1).minutes == 15


def test_save_and_load_round_trip():
    q, log = train_q_learning(0.2, 200, seed=3)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "q.npz"
        save_q_tables(path, {0.2: (q, log)})
        loaded_q, loaded_log = load_q_tables(path)[0.2]
    assert np.array_equal(q, loaded_q) and np.array_equal(log.rewards, loaded_log.rewards)


def test_running_mean():
    assert np.allclose(running_mean([2, 4, 6, 8], window=2), [2, 3, 5, 7])


# ------------------------------------------------------------------ lesson track


def test_peter_board_has_the_lesson_pieces():
    board = PeterBoard(8, 8, seed=13)
    counts = {cell: int((board.matrix == cell).sum()) for cell in Cell}
    assert counts[Cell.WOLF] == 1 and counts[Cell.APPLE] == 3 and counts[Cell.TREE] == 5
    assert counts[Cell.WATER] >= 3
    assert board.at() == Cell.EMPTY
    start = board.random_start(np.random.default_rng(0))
    assert board.is_valid(start) and board.at(start) == Cell.EMPTY
    assert not board.is_valid((8, 0))


def test_cartpole_discretisers():
    bins = BinDiscretiser(bins=(1, 1, 6, 12))
    assert bins([0.0, 0.0, -1.0, 9.0]) == (0, 0, 0, 11)  # outside the range: end bins
    assert bins([3.0, -3.0, 0.01, 0.1]) == (0, 0, 3, 6)
    assert lesson_discretise([0.3, -0.3, 0.025, 0.15]) == (1, -1, 2, 1)
    rng = random.Random(0)
    for _ in range(100):
        state = bins([rng.uniform(-3, 3) for _ in range(4)])
        assert all(0 <= s < n for s, n in zip(state, bins.bins, strict=True))


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} unit tests passed")
