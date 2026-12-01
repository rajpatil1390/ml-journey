"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 07-timeseries/tests/test_app.py

The app needs only the committed files in data/ and models/, and no network.
The test functions also run under pytest, if you have it.
"""

import datetime as dt
import socket
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).resolve().parents[1]
APP = MODULE_DIR / "app.py"
# `streamlit run` puts the script's folder on sys.path so `from src import ...` works; do the same.
sys.path.insert(0, str(MODULE_DIR))


def check(at: AppTest) -> AppTest:
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def run_app() -> AppTest:
    return check(AppTest.from_file(str(APP), default_timeout=120).run())


def metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def test_default_view_is_all_india_with_a_14_day_forecast():
    at = run_app()
    assert at.title[0].value == "⚡ Urja Drishti"
    assert not [w for w in at.warning if "statsmodels" in w.value]  # versions match
    assert at.selectbox(key="state").value == "All India"
    assert at.button_group(key="horizon").value == 14
    assert [tab.label for tab in at.tabs] == [
        ":material/show_chart: Forecast", ":material/lock: Lockdown impact",
        ":material/bar_chart: Drop by state"]
    shown = metrics(at)
    assert "14-day total (forecast)" in shown
    assert shown["Next day (forecast)"].endswith(" MU")
    # The data end on 31 Dec 2021, so the default forecast has no actuals to compare with.
    assert any("data end on 31 December 2021" in info.value for info in at.info)


def test_choosing_a_state_and_7_days_updates_the_forecast():
    at = run_app()
    at.selectbox(key="state").set_value("Maharashtra")
    at.button_group(key="horizon").set_value(7)
    check(at.run())
    assert at.subheader[0].value == "Maharashtra · West: the next 7 days"
    assert "7-day total (forecast)" in metrics(at)


def test_replaying_a_past_date_compares_with_what_happened():
    at = run_app()
    at.selectbox(key="state").set_value("Tamil Nadu")
    at.date_input(key="origin").set_value(dt.date(2019, 11, 6))
    check(at.run())
    replay = [s.value for s in at.success if s.value.startswith("Replay")]
    assert replay, "expected the replay message with the forecast's MAPE"
    assert "% off on average" in replay[0]


def test_lockdown_tab_shows_an_estimate_with_an_interval():
    at = run_app()
    shown = metrics(at)
    change = shown["Estimated change, 25 Mar - 30 Jun 2020"]
    assert change.startswith("-") and change.endswith("%")
    assert " to " in shown["90% interval"]
    notes = [w for w in at.warning if "model estimate" in w.value]
    assert notes, "the lockdown tab must say that the counterfactual is an estimate"
    ranking = next(frame.value for frame in at.dataframe if "rank" in frame.value.columns)
    assert len(ranking) == 34
    assert ranking["change_%"].is_monotonic_increasing


def test_drop_by_state_can_show_only_large_states():
    at = run_app()
    at.button_group(key="show").set_value("Large states (≥ 50 MU a day)")
    check(at.run())
    regions = next(frame.value for frame in at.dataframe if "region" in frame.value.columns
                   and "change %" in frame.value.columns)
    assert sorted(regions["region"]) == ["East", "North", "North-East", "South", "West"]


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
        at.selectbox(key="state").set_value("Delhi")
        check(at.run())
        assert at.subheader[0].value.startswith("Delhi")
    finally:
        socket.socket.connect = original_connect


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
