"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest.

AppTest runs the script in-process, simulates widget changes and lets us assert on what the
page shows, without opening a browser. Run from the repo root:

    python 05-clustering/tests/test_app.py

The app needs only the committed files in data/ and models/, and no network.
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

MOODS = ["Soulful & melancholic", "Upbeat & playful", "Modern studio sound", "Lilting & swaying",
         "Slow romantic"]


def check(at: AppTest) -> AppTest:
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def run_app() -> AppTest:
    return check(AppTest.from_file(str(APP), default_timeout=120).run())


def headings(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if m.value.startswith("### ")]


def pick_song(at: AppTest, name: str) -> AppTest:
    """Choose a song by its title. AppTest lists the options as the labels the user sees."""
    box = at.selectbox(key="song")
    position = next(i for i, label in enumerate(box.options) if label.startswith(name + " ·"))
    box.select_index(position)
    return check(at.run())


def test_default_song_shows_its_mood_and_five_similar_songs():
    at = run_app()
    assert not at.warning  # no version mismatch, models present
    box = at.selectbox(key="song")
    assert box.options[box.index] == "Lag Ja Gale Se Phir · Woh Kaun Thi (1964)"
    mood_heading = headings(at)[0]
    assert any(mood in mood_heading for mood in MOODS), mood_heading
    similar = at.dataframe[0].value
    assert len(similar) == 5
    assert list(similar.columns) == ["name", "album", "mood", "distance", "spotify_url"]
    assert similar["spotify_url"].str.startswith("https://open.spotify.com/track/").all()
    # Its re-issue on a compilation is the same recording, so it is the nearest neighbour.
    assert similar.loc[0, "name"] == 'Lag Ja Gale Se Phir (From "Woh Kaun Thi")'
    assert similar["distance"].is_monotonic_increasing
    assert {m.label for m in at.metric} == {"Danceability", "Energy", "Valence", "Acousticness",
                                            "Tempo"}


def test_picking_another_song_updates_mood_and_neighbours():
    at = pick_song(run_app(), "Rajnigandha Phool Tumhare")
    assert "Soulful & melancholic" in headings(at)[0]
    similar = at.dataframe[0].value
    assert "Rajnigandha Phool Tumhare" not in similar["name"].tolist()  # never itself
    assert len(similar) == 5


def test_mood_sliders_find_matching_songs():
    at = run_app()
    for key, value in {"energy": 0.3, "valence": 0.3, "acousticness": 0.95, "tempo": 100}.items():
        at.slider(key=key).set_value(value)
    check(at.run())
    target = next(h for h in headings(at) if "Closest mood" in h)
    assert "Soulful & melancholic" in target
    matches = at.dataframe[1].value
    assert len(matches) == 10
    assert matches["distance"].is_monotonic_increasing


def test_happy_danceable_settings_point_to_upbeat_songs():
    at = run_app()
    for key, value in {"energy": 0.45, "valence": 0.9, "acousticness": 0.9, "tempo": 125}.items():
        at.slider(key=key).set_value(value)
    check(at.run())
    assert "Upbeat & playful" in next(h for h in headings(at) if "Closest mood" in h)
    assert (at.dataframe[1].value["mood"].str.contains("Upbeat")).sum() >= 7


def test_map_and_trend_charts_are_plotly_with_every_mood():
    at = run_app()
    charts = at.get("plotly_chart")
    assert len(charts) == 2
    text = "\n".join(chart.proto.spec for chart in charts)
    for mood in MOODS:
        assert mood in text, mood
    assert "1990+ (mostly re-issues)" in text
    assert "Selected song" in text


def test_app_is_honest_about_interpretation_and_dates():
    at = run_app()
    captions = " ".join(c.value for c in at.caption)
    markdown = " ".join(m.value for m in at.markdown)
    assert "mostly the date of a compilation or re-issue" in captions
    assert "mood names are our interpretation" in captions
    assert "The mood names are our interpretation" in markdown
    assert "CC0" in captions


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
        at = pick_song(run_app(), "Aa Aa Bhi Ja")
        assert "Upbeat & playful" in headings(at)[0]
        assert len(at.dataframe[0].value) == 5
    finally:
        socket.socket.connect = original_connect


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
