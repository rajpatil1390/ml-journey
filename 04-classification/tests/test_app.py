"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 04-classification/tests/test_app.py

The app needs only the committed files in models/: no data/indian_food.csv and no network.
The test functions also run under pytest, if you have it.
"""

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


def type_ingredients(at: AppTest, text: str) -> AppTest:
    at.text_input(key="typed").set_value(text)
    return check(at.run())


def verdict(at: AppTest) -> str:
    """The cuisine headline, e.g. "🍛 Most likely **Indian** · 99%"."""
    return at.subheader[0].value


def understood(at: AppTest) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("**Understood as:**"))


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_default_example_is_north_indian_and_vegetarian():
    at = run_app()
    assert at.get("pills")[0].value == "🍛 Paneer butter masala"
    assert "**Indian**" in verdict(at)
    text = markdown_text(at)
    assert "### North ·" in text
    assert "Vegetarian" in text and "Non-vegetarian" not in text
    assert "Why this prediction?" in text
    assert "- **garam masala** pushes towards North (+" in text
    assert "Meat, fish or egg present: **no**" in text
    assert not at.dataframe  # no table of dataset rows anywhere


def test_hindi_free_text_is_translated():
    at = type_ingredients(run_app(), "dahi, jeera aur haldi; adrak, hari mirch, हींग")
    for name in ["yogurt", "cumin", "turmeric", "ginger", "green chilli", "asafoetida"]:
        assert f":orange-badge[{name}]" in understood(at), name
    assert "**Indian**" in verdict(at)


def test_editing_the_text_clears_the_example():
    at = type_ingredients(run_app(), "paneer, palak")
    assert at.get("pills")[0].value is None


def test_multiselect_shows_hindi_names_and_feeds_the_model():
    at = run_app()
    picker = at.multiselect(key="picked")
    assert "cumin (jeera · जीरा)" in picker.options
    at.text_input(key="typed").set_value("")
    picker.set_value(["soy sauce", "sesame oil", "scallion", "sesame seed", "beef"])
    check(at.run())
    assert "**Korean**" in verdict(at)


def test_sushi_is_japanese_and_skips_the_india_track():
    at = run_app()
    at.get("pills")[0].set_value("🍣 Sushi")
    check(at.run())
    assert at.text_input(key="typed").value.startswith("salmon")
    assert "**Japanese**" in verdict(at)
    assert at.info and "Not Indian" in at.info[0].value
    assert "Why this prediction?" not in markdown_text(at)


def test_butter_chicken_is_non_vegetarian_and_says_why():
    at = run_app()
    at.get("pills")[0].set_value("🍗 Butter chicken")
    check(at.run())
    assert "**Indian**" in verdict(at)
    assert "Non-vegetarian" in markdown_text(at)
    assert any("Contains chicken" in caption.value for caption in at.caption)
    text = markdown_text(at)
    assert "Meat, fish or egg present: **yes** (chicken)" in text
    assert "- **chicken**: +" in text and "points towards non-veg" in text


def test_common_ingredients_are_explained():
    at = type_ingredients(run_app(), "garlic, ginger, cumin, turmeric")
    assert any("left out by the cuisine model" in caption.value for caption in at.caption)


def test_empty_input_asks_for_ingredients():
    at = type_ingredients(run_app(), "")
    assert at.info and "Pick or type a few ingredients" in at.info[0].value
    assert not at.subheader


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
        assert "Why this prediction?" in markdown_text(at)
        for example in ["🍗 Butter chicken", "🥞 Masala dosa", "🍮 Rasgulla"]:
            at.get("pills")[0].set_value(example)
            check(at.run())
            assert "**Indian**" in verdict(at), example
            assert "pushes towards" in markdown_text(at), example
        assert not at.warning
    finally:
        socket.socket.connect = original_connect


def test_veg_caption_admits_the_rule_is_as_good():
    at = run_app()
    assert any("within noise" in caption.value for caption in at.caption)


def test_unknown_ingredients_do_not_get_a_made_up_answer():
    at = type_ingredients(run_app(), "sugar, salt, water")
    assert at.warning and "nothing to go on" in at.warning[0].value
    assert not at.subheader


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
