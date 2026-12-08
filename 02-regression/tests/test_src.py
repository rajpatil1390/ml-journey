"""Unit tests for src/ (cleaning, features) and for the two saved models in models/.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 02-regression/tests/test_src.py
"""

import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.data import (  # noqa: E402
    COLOR_FEATURES,
    ITEM_SIZES,
    MODELS_DIR,
    bushel_price,
    clean_color_data,
    clean_price_data,
    color_input_frame,
    day_to_date,
    load_raw,
    price_input_frame,
)
from src.models import build_color_model, build_price_model, color_target  # noqa: E402


def load_bundle(name: str) -> dict:
    return joblib.load(MODELS_DIR / f"{name}_model.joblib")


def raw_report(**changes) -> dict:
    """One raw market report with every field filled in; pass a column name to change it."""
    report = {
        "Date": "10/1/16",
        "City Name": "BOSTON",
        "Package": "bushel cartons",
        "Variety": "PIE TYPE",
        "Origin": "OHIO",
        "Item Size": "med",
        "Color": "ORANGE",
        "Low Price": 10.0,
        "High Price": 20.0,
    }
    return {**report, **changes}


# Cleaning


def test_bushel_price_converts_each_package_size():
    package = pd.Series(["1 1/9 bushel cartons", "1/2 bushel cartons", "bushel baskets"])
    per_bushel = bushel_price(pd.Series([10.0, 10.0, 10.0]), package)
    assert np.allclose(per_bushel, [9.0, 20.0, 10.0])


def test_price_cleaning_keeps_bushels_and_drops_gaps():
    raw = pd.DataFrame([
        raw_report(),
        raw_report(Package="1/2 bushel cartons"),
        raw_report(Package="24 inch bins"),  # not sold by the bushel
        raw_report(Variety=None),  # gap
    ])
    clean = clean_price_data(raw)
    assert clean["Price"].tolist() == [15.0, 30.0]  # mean of low and high, per bushel
    assert clean["Month"].tolist() == [10, 10]
    assert clean["DayOfYear"].tolist() == [275, 275]  # 2016 is a leap year
    assert clean.index.tolist() == [0, 1]


def test_color_cleaning_keeps_complete_orange_and_white_rows():
    raw = pd.DataFrame([
        raw_report(),
        raw_report(Color="WHITE"),
        raw_report(Color="STRIPED"),
        raw_report(Color=None),
        raw_report(**{"Item Size": None}),
    ])
    clean = clean_color_data(raw)
    assert clean.columns.tolist() == [*COLOR_FEATURES, "Color"]
    assert clean["Color"].tolist() == ["ORANGE", "WHITE"]
    assert color_target(clean).tolist() == [0, 1]


def test_committed_csv_gives_the_row_counts_in_the_readme():
    raw = load_raw()
    prices, colors = clean_price_data(raw), clean_color_data(raw)
    assert (len(raw), len(prices), len(colors)) == (1757, 415, 991)
    assert not prices.isna().any().any() and not colors.isna().any().any()
    assert prices["Price"].between(10, 52).all()
    assert color_target(colors).sum() == 156


# Features


def test_day_to_date_undoes_day_of_year():
    assert day_to_date(1) == date(2016, 1, 1)
    assert day_to_date(275) == date(2016, 10, 1)
    for day in (238, 275, 345):
        assert price_input_frame(day_to_date(day), {})["DayOfYear"].item() == day


def test_input_frames_have_the_training_columns():
    choices = {"Variety": "PIE TYPE", "City": "BOSTON", "Package": "bushel cartons"}
    row = price_input_frame(date(2016, 10, 1), choices)
    trained_on = clean_price_data(pd.DataFrame([raw_report()]))
    pd.testing.assert_frame_equal(row, trained_on[row.columns], check_dtype=False)

    shuffled = {column: raw_report()[column] for column in reversed(COLOR_FEATURES)}
    assert color_input_frame(shuffled).columns.tolist() == COLOR_FEATURES


def test_price_model_one_hot_encodes_and_ignores_unknown_values():
    train = pd.DataFrame({"DayOfYear": [270, 280], "City": ["BOSTON", "CHICAGO"]})
    model = build_price_model(["DayOfYear"], ["City"]).fit(train, [10.0, 20.0])
    new = pd.DataFrame({"DayOfYear": [275, 275], "City": ["CHICAGO", "MUMBAI"]})
    assert model.named_steps["encode"].transform(new).tolist() == [[275, 0, 1], [275, 0, 0]]


def test_color_model_keeps_the_order_of_sizes():
    sizes = pd.DataFrame([raw_report(**{"Item Size": size}) for size in ITEM_SIZES])
    target = [0, 1, 0, 1, 0, 1, 0]
    model = build_color_model(sizes).fit(sizes[COLOR_FEATURES], target)
    encoded = model.named_steps["encode"].transform(sizes[COLOR_FEATURES])
    assert encoded[:, 0].tolist() == list(range(len(ITEM_SIZES)))


# Saved models


def test_saved_models_match_the_installed_scikit_learn():
    for name in ("price", "color"):
        assert load_bundle(name)["sklearn_version"] == sklearn.__version__, name


def test_saved_price_model_is_close_on_the_reports():
    price = load_bundle("price")
    reports = clean_price_data(load_raw())
    predicted = price["model"].predict(reports[price["numeric"] + price["categorical"]])
    assert price["rows"] == len(reports)
    # The model was refitted on these rows, so this catches a broken file, not overfitting.
    assert np.abs(predicted - reports["Price"]).mean() < 2


def test_saved_price_model_stays_in_a_sane_range_all_season():
    """Every combination in the data, on every day the app's date picker allows."""
    price = load_bundle("price")
    first_day, last_day = price["season"]
    grid = pd.DataFrame([
        {"DayOfYear": day, **dict(zip(price["categorical"], combination, strict=True))}
        for combination in price["seen_combinations"]
        for day in range(first_day, last_day + 1)
    ])
    predicted = price["model"].predict(grid[price["numeric"] + price["categorical"]])
    # Real reports run from US$ 10.80 to 51.50 per bushel.
    assert predicted.min() > 0 and predicted.max() < 60, (predicted.min(), predicted.max())


def test_saved_color_model_gives_sane_chances():
    color = load_bundle("color")
    reports = clean_color_data(load_raw())
    white = color["model"].predict_proba(reports[COLOR_FEATURES])[:, 1]
    assert color["rows"] == len(reports)
    assert ((white >= 0) & (white <= 1)).all()
    # Always answering "orange" would score 0.84.
    assert ((white >= 0.5) == color_target(reports)).mean() > 0.9
    assert white[reports["Variety"] == "HOWDEN WHITE TYPE"].mean() > 0.8
    assert white[reports["Variety"] == "HOWDEN TYPE"].mean() < 0.1


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} unit tests passed")
