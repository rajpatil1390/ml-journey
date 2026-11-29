"""Tests for the Flask version (flask_app/app.py) using Flask's built-in test client.

Run from the repo root (needs flask_app/requirements.txt installed):

    python 03-web-app/tests/test_flask_app.py

The test functions also run under pytest, if you have it.
"""

import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from flask_app.app import app  # noqa: E402
from src.crops import EXAMPLE_FIELDS  # noqa: E402

client = app.test_client()


def test_home_shows_form():
    response = client.get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Fasal Salah" in page
    assert 'name="rainfall"' in page


def test_example_prefills_form():
    page = client.get("/", query_string={"example": "Dry rabi field"}).get_data(as_text=True)
    assert 'name="humidity" value="17"' in page


def test_predict_returns_top_three_in_english_and_hindi():
    response = client.post("/predict", data=EXAMPLE_FIELDS["Wet kharif paddy field"])
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Top 3 crops" in page
    assert page.count('class="crop"') == 3
    assert "Rice" in page and "चावल" in page


def test_predict_rejects_text_and_out_of_range_values():
    bad = {**EXAMPLE_FIELDS["Dry rabi field"], "ph": "acidic", "rainfall": "5000"}
    response = client.post("/predict", data=bad)
    assert response.status_code == 400
    page = response.get_data(as_text=True)
    assert "Soil pH: please enter a number." in page
    assert "Rainfall must be between 20 and 300." in page
    assert "Top 3 crops" not in page


def test_predict_rejects_missing_field():
    data = dict(EXAMPLE_FIELDS["Dry rabi field"])
    data.pop("N")
    assert client.post("/predict", data=data).status_code == 400


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} Flask tests passed")
