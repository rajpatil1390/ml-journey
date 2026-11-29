"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 03-web-app/tests/test_app.py

The test functions also run under pytest, if you have it.
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).resolve().parents[1]
APP = MODULE_DIR / "app.py"
# `streamlit run` puts the script's folder on sys.path so `from src import ...` works; do the same.
sys.path.insert(0, str(MODULE_DIR))

from src.crops import EXAMPLE_FIELDS, FEATURES  # noqa: E402

# Conditions between several crops in the data, so no crop gets a clear majority.
UNCERTAIN_FIELD = {
    "N": 60, "P": 50, "K": 40, "temperature": 28.0, "humidity": 70, "ph": 6.5, "rainfall": 60,
}


def run_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def top_crops(at: AppTest) -> list[str]:
    """English names on the three result cards, best first."""
    medals = ("🥇", "🥈", "🥉")
    cards = [m.value for m in at.markdown if m.value.startswith(medals)]
    return [card.split("**")[1] for card in cards]


def set_field(at: AppTest, values: dict) -> AppTest:
    for name, value in values.items():
        at.slider(key=name).set_value(value)
    at.run()
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def test_sliders_cover_the_dataset_ranges():
    at = run_app()
    sliders = {slider.key: slider for slider in at.slider}
    assert set(sliders) == {feature.name for feature in FEATURES}
    for feature in FEATURES:
        slider = sliders[feature.name]
        assert (slider.min, slider.max, slider.value) == (feature.min, feature.max, feature.default)


def test_default_field_recommends_rice_in_english_and_hindi():
    at = run_app()
    assert top_crops(at) == ["Rice", "Jute", "Apple"]
    assert len(at.metric) == 3
    assert any("चावल" in m.value for m in at.markdown)
    assert at.success and "Rice / चावल" in at.success[0].value


def test_example_field_fills_the_sliders():
    at = run_app()
    at.get("pills")[0].set_value("Dry rabi field").run()
    assert not at.exception
    assert at.slider(key="humidity").value == EXAMPLE_FIELDS["Dry rabi field"]["humidity"]
    assert top_crops(at)[0] == "Chickpea"


def test_moving_a_slider_clears_the_example():
    at = run_app()
    at.get("pills")[0].set_value("Black cotton soil").run()
    assert top_crops(at)[0] == "Cotton"
    set_field(at, {"rainfall": 100})
    assert at.get("pills")[0].value is None


def test_uncertain_field_says_so():
    at = set_field(run_app(), UNCERTAIN_FIELD)
    assert not at.success
    assert at.info and "No crop is a clear match" in at.info[0].value
    probabilities = [int(metric.value.rstrip("%").lstrip("<")) for metric in at.metric]
    assert probabilities == sorted(probabilities, reverse=True)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
