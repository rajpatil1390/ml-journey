"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 08-reinforcement/tests/test_app.py

The app needs only the committed files in models/, and no network.
The test functions also run under pytest, if you have it.
"""

import re
import socket
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).resolve().parents[1]
APP = MODULE_DIR / "app.py"
# `streamlit run` puts the script's folder on sys.path so `from src import ...` works; do the same.
sys.path.insert(0, str(MODULE_DIR))

from src.dabbawala_env import REWARDS  # noqa: E402


def check(at: AppTest) -> AppTest:
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def run_app() -> AppTest:
    return check(AppTest.from_file(str(APP), default_timeout=120).run())


def metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def learned_route(at: AppTest) -> str:
    heading = "#### Learned route: "
    return next(m.value for m in at.markdown if m.value.startswith(heading)).removeprefix(heading)


def sidebar_text(at: AppTest) -> str:
    return " ".join(markdown.value for markdown in at.sidebar.markdown)


def test_default_view_loads_the_saved_q_table():
    at = run_app()
    assert at.title[0].value == "🍱 Dabbawala Q"
    assert at.slider(key="monsoon").value == 0.1
    assert at.slider(key="episodes").value == 2000
    assert "loaded from `models/q_tables.npz`" in sidebar_text(at)
    assert [tab.label for tab in at.tabs] == [
        ":material/route: Route", ":material/grid_on: Q-values",
        ":material/show_chart: Learning curve", ":material/leaderboard: Compare agents",
        ":material/info: How it works"]
    shown = metrics(at)
    assert shown["Q-learning delivery"].endswith(" min")
    assert shown["Map app (BFS) delivery"] == "36.0 min"
    assert learned_route(at) == "pothole lane"
    grid = next(m.value for m in at.markdown if "grid-template-columns" in m.value)
    assert grid.count("🍱") == 1 and "🏢" in grid and "🚦" in grid


def test_heavy_monsoon_switches_to_the_sea_face_road():
    at = run_app()
    at.slider(key="monsoon").set_value(0.3)
    check(at.run())
    assert learned_route(at) == "sea-face road"
    assert metrics(at)["Q-learning delivery"] == "19.0 min"
    assert at.subheader[0].value == "The sea-face road"


def test_other_settings_are_trained_live():
    at = run_app()
    at.slider(key="episodes").set_value(1500)
    at.slider(key="monsoon").set_value(0.0)
    check(at.run())
    assert "trained live in" in sidebar_text(at)
    assert metrics(at)["Q-learning delivery"] == "15.0 min"
    at.slider(key="episodes").set_value(100)  # too few trips: the app still runs
    check(at.run())


def test_play_animates_the_trip_and_the_chai_layer_switches():
    at = run_app()
    at.button(key="play").click()
    check(at.run())
    assert any(m.value.startswith("🏢 Delivered in") for m in at.markdown)
    at.button_group(key="chai_layer").set_value("After chai")
    check(at.run())


def test_sample_trip_is_typical_not_a_freak_one():
    """The trip beside the map used to be a fixed seed: 39 minutes next to an 18.1 average."""
    at = run_app()
    for monsoon in (0.1, 0.05, 0.15, 0.3):
        at.slider(key="monsoon").set_value(monsoon)
        check(at.run())
        text = next(m.value for m in at.markdown if "test trip at p =" in m.value)
        trip = int(re.search(r"\*\*(\d+) minutes\*\*", text).group(1))
        average = float(metrics(at)["Q-learning delivery"].removesuffix(" min"))
        # Trips differ by whole slips, so the closest one is at most half a slip away.
        assert abs(trip - average) <= REWARDS.slip_delay / 2 + 0.05, (monsoon, trip, average)


def test_route_name_is_never_in_a_card_that_cuts_it_off():
    """st.metric shortens long values ("sea-face ro…"), so cards hold only minutes."""
    at = run_app()
    for monsoon, route in ((0.1, "pothole lane"), (0.3, "sea-face road")):
        at.slider(key="monsoon").set_value(monsoon)
        check(at.run())
        assert [m.value for m in at.metric if not m.value.endswith(" min")] == []
        assert learned_route(at) == route


def test_q_table_note_is_normal_text_not_a_faded_caption():
    """Streamlit fades captions: our yellow became dark olive on the black sidebar."""
    at = run_app()
    assert not at.sidebar.caption
    assert "Q-table loaded from" in sidebar_text(at)
    at.slider(key="episodes").set_value(1500)
    check(at.run())
    assert not at.sidebar.caption
    assert "Q-table trained live in" in sidebar_text(at)


def test_compare_tab_lists_every_agent():
    at = run_app()
    table = next(frame.value for frame in at.dataframe if "agent" in frame.value.columns)
    assert list(table["agent"]) == [
        "Q-learning", "BFS shortest path (ignores jams)", "BFS avoiding jams", "Random moves",
        "Best possible (value iteration)"]
    q, best = table.set_index("agent").loc[["Q-learning", "Best possible (value iteration)"],
                                           "avg minutes"]
    assert abs(q - best) < 0.5


def test_runs_offline():
    """Every connection to another machine fails during this test, as without internet.
    Loopback stays allowed: on Windows, asyncio's event loop talks to itself over 127.0.0.1."""
    original_connect = socket.socket.connect

    def refuse_remote(sock, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return original_connect(sock, address, *args, **kwargs)
        raise OSError(f"network disabled for this test: {address}")

    socket.socket.connect = refuse_remote
    try:
        at = run_app()
        at.slider(key="monsoon").set_value(0.2)
        check(at.run())
        assert learned_route(at) == "sea-face road"
    finally:
        socket.socket.connect = original_connect


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
