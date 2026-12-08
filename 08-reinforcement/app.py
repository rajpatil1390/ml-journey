"""Dabbawala Q: Streamlit app for module 08 (Reinforcement Learning).

A Mumbai dabbawala learns the fastest tiffin route from Churchgate station to an office with
Q-learning. Pick the monsoon intensity and the number of training trips; the app trains a
Q-table (cached), draws and animates the learned route, shows the Q-values as a heatmap with
policy arrows and the learning curve, and compares the delivery time with a shortest-path (BFS)
agent and a random agent.

The Q-tables trained in notebooks/03_dabbawala_q.ipynb are loaded from models/ when the sliders
match their settings; any other setting is trained live in well under a second.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 08-reinforcement/app.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dabbawala_env import (
    CHAI,
    JAM,
    MUMBAI_MAP,
    POTHOLE,
    REWARDS,
    TILE_EMOJI,
    DabbawalaEnv,
    reward_table,
    route_name,
)
from src.qlearning import (
    bfs_policy,
    evaluate,
    load_q_tables,
    q_policy,
    random_policy,
    train_q_learning,
    typical_trip,
    value_iteration,
)
from src.views import agents_chart, grid_html, learning_curve, q_heatmap

MODULE_DIR = Path(__file__).resolve().parent
Q_TABLES_PATH = MODULE_DIR / "models" / "q_tables.npz"
CARD_PATH = MODULE_DIR / "models" / "model_card.json"
SEED = 0
TEST_TRIPS = 300
EVENT_TEXT = {
    "road": "", "pothole": "🌧️ crossed a pothole without slipping", "bump": "bumped into a wall",
    "slip": f"🌧️ slipped in a pothole: +{REWARDS.slip_delay} min",
    "jam": f"🚦 stuck in a traffic jam: +{REWARDS.jam_delay} min", "chai": "☕ cutting chai, +2 bonus",
}


@st.cache_resource
def load_saved():
    """The notebook's Q-tables and model card, loaded once per server process."""
    return load_q_tables(Q_TABLES_PATH), json.loads(CARD_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=64)
def train_live(monsoon: float, episodes: int):
    start = time.perf_counter()
    q, log = train_q_learning(monsoon, episodes, seed=SEED)
    return q, log, time.perf_counter() - start


def get_q_table(monsoon: float, episodes: int):
    """(Q-table, training log, where it came from). Same settings as the notebook: load the
    saved table; anything else: train now (cached)."""
    saved, card = load_saved()
    if episodes == card["episodes"] and monsoon in saved:
        q, log = saved[monsoon]
        return q, log, "loaded from `models/q_tables.npz` (trained in notebook 03)"
    q, log, seconds = train_live(monsoon, episodes)
    return q, log, f"trained live in {seconds:.2f} s"


@st.cache_data(show_spinner=False)
def best_possible(monsoon: float):
    return value_iteration(DabbawalaEnv(monsoon=monsoon))


@st.cache_data(show_spinner=False, max_entries=64)
def compare_agents(monsoon: float, episodes: int) -> pd.DataFrame:
    """Average delivery time of every agent over the same number of test trips."""
    q, _, _ = get_q_table(monsoon, episodes)
    env = DabbawalaEnv(monsoon=monsoon)
    agents = {
        "Q-learning": q_policy(q),
        "BFS shortest path (ignores jams)": bfs_policy(env),
        "BFS avoiding jams": bfs_policy(env, avoid=JAM),
        "Random moves": random_policy,
        "Best possible (value iteration)": q_policy(best_possible(monsoon)),
    }
    rows = []
    for name, policy in agents.items():
        result = evaluate(policy, monsoon, runs=TEST_TRIPS)
        rows.append({"agent": name, "avg minutes": result["avg_minutes"],
                     "on time %": result["on_time_pct"], "avg reward": result["avg_reward"]})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False, max_entries=64)
def sample_trip(monsoon: float, episodes: int):
    """The trip to draw and play: a typical one of the test trips behind the average."""
    q, _, _ = get_q_table(monsoon, episodes)
    return typical_trip(q_policy(q), monsoon, runs=TEST_TRIPS)


def describe(path) -> str:
    tiles = [MUMBAI_MAP[r][c] for r, c in path]
    parts = [f"{len(path) - 1} moves", f"{tiles.count(POTHOLE)} potholes",
             f"{tiles.count(JAM)} jams"]
    if CHAI in tiles:
        parts.append("a chai stop ☕")
    return ", ".join(parts)


st.set_page_config(page_title="Dabbawala Q", page_icon="🍱", layout="wide")
st.title("🍱 Dabbawala Q")
st.caption(
    "A Mumbai dabbawala learns the fastest tiffin route from Churchgate station 🚉 to the "
    "office 🏢 with Q-learning · ML Journey · Module 08: Reinforcement Learning"
)

with st.sidebar:
    st.header("Trip settings")
    monsoon = st.slider(
        "🌧️ Monsoon intensity p", 0.0, 0.5, 0.1, 0.05, key="monsoon",
        help=f"Chance of slipping in a pothole. A slip costs {REWARDS.slip_delay} extra minutes.",
    )
    episodes = st.slider(
        "Training episodes (trips)", 100, 5000, 2000, 100, key="episodes",
        help="How many practice trips the dabbawala makes before the test.",
    )
    monsoon = round(monsoon, 2)
    st.divider()
    st.markdown(
        "**Map**  \n🚉 Churchgate station · 🏢 office  \n🚦 traffic jam "
        f"(+{REWARDS.jam_delay} min) · 🌧️ pothole  \n☕ chai tapri (+2 bonus) · ⬛ building  \n"
        f"⏰ deadline: {REWARDS.deadline} minutes"
    )

q, log, source = get_q_table(monsoon, episodes)
results = compare_agents(monsoon, episodes)
minutes = results.set_index("agent")["avg minutes"]
trip = sample_trip(monsoon, episodes)

# Not a caption: Streamlit fades those, which is hard to read on the black sidebar.
st.sidebar.markdown(f"Q-table {source}.")

# Full width, because st.metric cuts long text off ("sea-face ro…").
st.markdown(f"#### Learned route: {route_name(trip.path)}")
c1, c2, c3 = st.columns(3)
q_minutes = minutes["Q-learning"]
c1.metric("Q-learning delivery", f"{q_minutes:.1f} min", border=True, height="stretch",
          help=f"Average over {TEST_TRIPS} test trips with the learned policy, no exploring.")
for column, agent, label in ((c2, "BFS shortest path (ignores jams)", "Map app (BFS) delivery"),
                             (c3, "Random moves", "Random delivery")):
    column.metric(label, f"{minutes[agent]:.1f} min", f"{minutes[agent] - q_minutes:+.1f} min",
                  delta_color="inverse", border=True, height="stretch",
                  help="Difference from Q-learning; late trips count until the deadline.")

route_tab, q_tab, curve_tab, compare_tab, how_tab = st.tabs([
    ":material/route: Route", ":material/grid_on: Q-values", ":material/show_chart: Learning curve",
    ":material/leaderboard: Compare agents", ":material/info: How it works"])

with route_tab:
    left, right = st.columns([3, 2], gap="large")
    with left:
        board = st.empty()
        board.markdown(grid_html(MUMBAI_MAP, trip.path), unsafe_allow_html=True)
        clock = st.empty()
    with right:
        st.subheader(f"The {route_name(trip.path)}")
        st.write(f"{describe(trip.path)}. A typical test trip at p = {monsoon}: "
                 f"**{trip.minutes} minutes**, {'on time ✅' if trip.on_time else 'late ⏰'}.")
        if trip.on_time and monsoon > 0 and any(MUMBAI_MAP[r][c] == POTHOLE for r, c in trip.path):
            st.write(f"Every slip adds {REWARDS.slip_delay} minutes, so the average over "
                     f"{TEST_TRIPS} trips is {minutes['Q-learning']:.1f}.")
        notes = [f"minute {trip.clocks[i + 1]}: {EVENT_TEXT[e]}"
                 for i, e in enumerate(trip.events) if EVENT_TEXT[e]]
        if notes:
            st.markdown("\n".join(f"- {note}" for note in notes))
        play = st.button("Play the trip", key="play", icon=":material/play_arrow:", type="primary")
    if play:
        for i in range(len(trip.path)):
            board.markdown(grid_html(MUMBAI_MAP, trip.path, upto=i), unsafe_allow_html=True)
            event = EVENT_TEXT[trip.events[i - 1]] if i else "leaving Churchgate station"
            clock.markdown(f"⏱️ **minute {trip.clocks[i]}** {event}")
            time.sleep(0.15)
        clock.markdown(f"🏢 Delivered in **{trip.minutes} minutes**." if trip.on_time else
                       f"⏰ Missed the {REWARDS.deadline}-minute deadline.")

with q_tab:
    layer = st.segmented_control("Show the Q-table", ["Before chai", "After chai"],
                                 default="Before chai", key="chai_layer")
    left, right = st.columns([3, 2], gap="large")
    left.altair_chart(q_heatmap(DabbawalaEnv(monsoon=monsoon), q, layer == "After chai"))
    right.markdown(
        "Each cell shows the **best Q-value** there (yellow = a quick delivery ahead, black = a "
        "long way or a jam ahead) and the **arrow** of the best move: together the arrows are the "
        "learned policy.\n\nThe state also remembers whether the dabbawala has had his chai, so "
        "there are two layers. Cells nobody visits during training keep values near 0 and random "
        "arrows."
    )

with curve_tab:
    st.caption(f"{episodes} training trips at p = {monsoon}. Grey: each trip; black: the mean of "
               "the last 50. Early trips wander until the deadline (red line) stops them; the "
               "curve drops as exploring (epsilon) falls and the dabbawala uses what he learned.")
    left, right = st.columns(2)
    left.altair_chart(learning_curve(log, "minutes", deadline=REWARDS.deadline))
    right.altair_chart(learning_curve(log, "reward"))
    first, last = log.minutes[:100].mean(), log.minutes[-100:].mean()
    st.write(f"First 100 trips: **{first:.1f} min** on average; last 100: **{last:.1f} min** "
             "(still exploring 5% of the time).")

with compare_tab:
    st.altair_chart(agents_chart(results, REWARDS.deadline))
    st.dataframe(results, hide_index=True, column_config={
        "avg minutes": st.column_config.NumberColumn(format="%.1f"),
        "on time %": st.column_config.NumberColumn(format="%.0f%%"),
        "avg reward": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"{TEST_TRIPS} test trips per agent at p = {monsoon}; the red line is the deadline. "
               "BFS takes the fewest moves, like a map app without live traffic. Value iteration "
               "uses the exact rules of the map, which Q-learning never sees.")
    _, card = load_saved()
    with st.expander("Notebook 03 results: average delivery minutes per monsoon level"):
        table = pd.DataFrame(card["results"]).pivot(
            index="agent", columns="monsoon p", values="avg_minutes")
        st.dataframe(table.rename(columns=lambda p: f"p = {p}"), column_config={
            col: st.column_config.NumberColumn(format="%.1f")
            for col in [f"p = {p}" for p in table.columns]})
        st.caption(f"{card['episodes']} training trips, {card['evaluation_trips']} test trips "
                   "per agent and level.")

with how_tab:
    st.subheader("Rewards")
    st.dataframe(pd.DataFrame(reward_table()), hide_index=True)
    st.markdown(
        "The reward is minus the minutes on the clock, so the most reward means the fastest "
        "delivery, plus a bonus for chai and for delivering, and a penalty for being late.\n\n"
        "**Q-learning** keeps a table Q(state, move): how much reward it expects from here. "
        "After every move it nudges one entry towards *reward + gamma × best Q of the next cell*.\n"
        "- **alpha = 0.1** (learning rate): how much one trip changes the table. Too high and one "
        "unlucky slip scares him off a street; too low and he learns nothing in time.\n"
        "- **gamma = 0.95** (discount): how much later minutes count. At 0.5 the office 15 moves "
        "away is worth almost nothing and he cannot plan the route.\n"
        "- **epsilon: 1 → 0.05** (exploration): the chance of trying a random street instead of "
        "the best known one. It falls during training: explore first, then use what he learned.\n"
        f"\n**Map:** {TILE_EMOJI[JAM]} the main road is shortest (9 moves) but jammed; "
        f"{TILE_EMOJI[POTHOLE]} the pothole lane takes 15 moves; the sea-face road takes 19 moves "
        "and is always clear. A toy map with hand-made rewards: the point is how the agent "
        "learns, not real Mumbai traffic."
    )
