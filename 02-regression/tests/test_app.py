"""Headless tests for both tabs of the Streamlit app (app.py) with Streamlit's AppTest.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 02-regression/tests/test_app.py

Every app run happens with remote connections blocked and pandas.read_csv disabled, so the
tests also prove that the app needs only the committed files in models/.
"""

import socket
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).resolve().parents[1]
# `streamlit run` puts the script's folder on sys.path so `from src import ...` works; do the same.
sys.path.insert(0, str(MODULE_DIR))

PRICE_TAB, COLOR_TAB = 0, 1
_connect = socket.socket.connect


def _refuse_remote(sock, address, *args, **kwargs):
    """Loopback stays allowed: on Windows, asyncio's event loop talks to itself over 127.0.0.1."""
    host = address[0] if isinstance(address, tuple) else address
    if host in ("127.0.0.1", "::1", "localhost"):
        return _connect(sock, address, *args, **kwargs)
    raise OSError(f"network disabled for this test: {address}")


def run(at: AppTest) -> AppTest:
    """Run the script offline and without any CSV, and fail on any exception or warning."""
    no_csv = AssertionError("the app must not read a CSV")
    with (
        patch.object(socket.socket, "connect", _refuse_remote),
        patch("pandas.read_csv", side_effect=no_csv),
    ):
        at.run()
    assert not at.exception, [exception.message for exception in at.exception]
    assert not at.warning, [warning.value for warning in at.warning]
    return at


def run_app() -> AppTest:
    return run(AppTest.from_file(str(MODULE_DIR / "app.py"), default_timeout=120))


def price(at: AppTest) -> float:
    """'US$ 16.50' -> 16.5"""
    metric = at.tabs[PRICE_TAB].metric[0]
    assert metric.label == "Predicted price per bushel"
    return float(metric.value.removeprefix("US$ "))


def chance_white(at: AppTest) -> int:
    """'5%' -> 5"""
    metric = at.tabs[COLOR_TAB].metric[0]
    assert metric.label == "Chance it's white"
    return int(metric.value.rstrip("%"))


def color_text(at: AppTest) -> str:
    return "\n".join(markdown.value for markdown in at.tabs[COLOR_TAB].markdown)


def test_both_tabs_show_a_prediction_on_load():
    at = run_app()
    assert [tab.label for tab in at.tabs] == ["Price predictor", "Color classifier"]
    assert 10 < price(at) < 25  # a pie pumpkin in a 1 1/9 bushel carton, Chicago, 1 October
    assert 0 <= chance_white(at) <= 100
    assert not at.info  # both models are there, and the starting combination is in the data


def test_price_tab_follows_the_inputs():
    at = run_app()
    before = price(at)
    at.button_group(key="price_variety").set_value("MINIATURE")
    at.button_group(key="price_package").set_value("1/2 bushel cartons")
    run(at)
    assert before < price(at) < 60  # half-bushel cartons of miniatures cost more per bushel
    assert not at.info


def test_price_tab_flags_a_combination_that_is_not_in_the_data():
    at = run_app()
    at.button_group(key="price_variety").set_value("FAIRYTALE")
    run(at)
    assert price(at) >= 0
    assert "Treat the price as a rough guess" in at.tabs[PRICE_TAB].info[0].value


def test_color_tab_tells_white_from_orange():
    at = run_app()
    at.selectbox(key="color_variety").set_value("HOWDEN WHITE TYPE")
    run(at)
    assert chance_white(at) >= 50
    assert "**White (ghost) pumpkin**" in color_text(at)
    at.selectbox(key="color_variety").set_value("HOWDEN TYPE")
    run(at)
    assert chance_white(at) < 50
    assert "**Orange pumpkin**" in color_text(at)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
