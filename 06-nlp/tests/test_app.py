"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 06-nlp/tests/test_app.py

The app needs only the committed files in data/ and models/: no review dataset, no network.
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


def sentiment_heading(at: AppTest) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("### "))


def captions(at: AppTest) -> str:
    return " ".join(c.value for c in at.caption)


def type_review(at: AppTest, text: str) -> AppTest:
    at.text_area(key="review").set_value(text)
    return check(at.run())


def pick_example(at: AppTest, name: str) -> AppTest:
    at.get("pills")[0].set_value(name)
    return check(at.run())


def open_view(at: AppTest, view: str) -> AppTest:
    at.get("segmented_control")[0].set_value(view)
    return check(at.run())


def test_default_hinglish_review_shows_sentiment_words_and_aspects():
    at = run_app()
    assert not at.warning  # model present, scikit-learn version matches
    assert at.text_area(key="review").value.startswith("Camera bahut accha hai lekin")
    assert sentiment_heading(at).split()[-1] in {"Positive", "Neutral", "Negative"}
    assert "confident" in captions(at)
    hinglish = next(m.value for m in at.markdown if m.value.startswith("**Hinglish understood"))
    assert "accha → good" in hinglish and "bekar → useless" in hinglish
    # One card per aspect, each scored on its own clause.
    assert "“Camera bahut accha hai”" in captions(at)
    assert "“battery bekar hai”" in captions(at)
    badges = " ".join(m.value for m in at.markdown)
    assert ":blue-badge[:material/thumb_up: Positive]" in badges
    assert ":red-badge[:material/thumb_down: Negative]" in badges


def test_hinglish_complaint_is_negative_only_with_the_hinglish_layer():
    at = pick_example(run_app(), "Hinglish, unhappy")
    assert at.text_area(key="review").value.startswith("Bakwas product")
    assert sentiment_heading(at).endswith("Negative")
    at.toggle(key="hinglish").set_value(False)
    check(at.run())
    assert not sentiment_heading(at).endswith("Negative")
    assert not any(m.value.startswith("**Hinglish understood") for m in at.markdown)


def test_english_complaint_finds_display_service_and_price():
    at = pick_example(run_app(), "English, unhappy")
    assert sentiment_heading(at).endswith("Negative")
    titles = {m.value for m in at.markdown if m.value.startswith("**") and m.value.endswith("**")}
    assert {"**🖥️ Display**", "**🧑‍🔧 Service**", "**💰 Price / value**"} <= titles
    assert "worst service" in captions(at)
    assert ":blue-badge" not in " ".join(m.value for m in at.markdown)  # no positive aspect


def test_known_limitation_example_is_shown_openly():
    """The app shows a review the model gets wrong, and says why, instead of hiding it."""
    at = pick_example(run_app(), "Known limitation")
    assert at.text_area(key="review").value == "Product is great but delivery was very late"
    assert sentiment_heading(at).endswith("Positive")  # the known failure
    titles = {m.value for m in at.markdown if m.value.startswith("**") and m.value.endswith("**")}
    assert "**🚚 Delivery**" in titles
    assert ":blue-badge[:material/thumb_up: Positive]" in " ".join(m.value for m in at.markdown)
    notes = [info.value for info in at.info]
    assert any("Star ratings judge the product, not the courier" in note for note in notes)
    # The note belongs to that example only: once the text is edited, it goes away.
    at = type_review(at, "Product is great but delivery was very late. Courier was rude.")
    assert not any("not the courier" in info.value for info in at.info)


def test_devanagari_example_is_understood():
    at = pick_example(run_app(), "हिंदी")
    hinglish = next(m.value for m in at.markdown if m.value.startswith("**Hinglish understood"))
    assert "अच्छा → good" in hinglish and "कैमरा → camera" in hinglish


def test_empty_and_unknown_text_do_not_guess():
    at = type_review(run_app(), "   ")
    assert at.info and "Type or paste a review" in at.info[0].value
    at = type_review(at, "xqzt vbnm")
    assert at.warning and "vocabulary" in at.warning[0].value


def test_word_list_comparison_and_model_input():
    at = type_review(run_app(), "Paisa vasool, ekdum mast")
    assert at.code[0].value == "value for money very awesome"
    assert any("TextBlob word list" in m.value for m in at.markdown)


def test_batch_mode_scores_the_sample():
    at = open_view(run_app(), "batch")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Reviews"] == "52"
    assert sum(int(metrics[k].rstrip("%")) for k in ("Positive", "Neutral", "Negative")) in (
        99, 100, 101)
    table = at.dataframe[0].value
    assert list(table.columns) == ["review", "sentiment", "confidence", "aspects"]
    assert len(table) == 52
    assert table["confidence"].between(0, 1).all()
    assert at.get("download_button")


def test_batch_mode_reads_an_uploaded_csv():
    at = open_view(run_app(), "batch")
    at.get("segmented_control")[1].set_value("Upload a CSV")
    check(at.run())
    assert at.info  # asks for a file
    csv = (b"id,comment\n1,Battery backup bahut bekar hai\n2,Superb camera and fast delivery\n"
           b"3,Average product for the price\n")
    at.file_uploader[0].upload("my_reviews.csv", csv)
    check(at.run())
    assert at.selectbox[0].value == "comment"  # guessed from the column name
    table = at.dataframe[0].value
    assert len(table) == 3
    assert table.loc[0, "sentiment"] == "negative" and "Battery negative" in table.loc[0, "aspects"]


def test_batch_mode_reads_a_latin1_csv():
    at = open_view(run_app(), "batch")
    at.get("segmented_control")[1].set_value("Upload a CSV")
    check(at.run())
    at.file_uploader[0].upload("old.csv", "text\nCafé-quality coffee maker, works well\n"
                               .encode("latin-1"))
    check(at.run())
    assert len(at.dataframe[0].value) == 1


def test_how_it_works_shows_the_model_card():
    at = open_view(run_app(), "about")
    scores = at.dataframe[0].value
    deployed = scores[scores["model"].str.endswith("(deployed)")]
    assert len(deployed) == 1
    assert {"VADER (word list)", "TextBlob (word list)"} <= set(scores["model"])
    assert any("Limitations" in m.value for m in at.markdown)


def test_dataset_is_credited_but_not_branded():
    """The footer credits the dataset (licence and link); the site is named only in the README."""
    for view in ("review", "batch", "about"):
        at = open_view(run_app(), view)
        page = " ".join(e.value for kind in ("markdown", "caption", "html", "info", "warning")
                        for e in at.get(kind) if isinstance(getattr(e, "value", None), str))
        assert "flipkart" not in page.lower(), view
    assert "ODbL" in captions(at) and "06-nlp#dataset" in captions(at)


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
        at = pick_example(run_app(), "English, happy")
        assert sentiment_heading(at).endswith("Positive")
        open_view(at, "batch")
        assert len(at.dataframe[0].value) == 52
    finally:
        socket.socket.connect = original_connect


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
