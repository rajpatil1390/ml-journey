"""Tests for the India-track helpers in src/indian.py, on a tiny made-up dataset.

No network and no Indian Food 101 needed. Run from the repo root:

    python 04-classification/tests/test_indian.py
"""

import sys
import tempfile
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.cuisine import load_cuisine_card  # noqa: E402
from src.indian import (  # noqa: E402
    NON_VEG,
    VEG,
    KeywordVegRule,
    load_indian_card,
    load_indian_food,
    n_splits_for,
    non_veg_ingredients,
    prepare,
)
from src.ingredients import normalize_ingredient  # noqa: E402

CSV = """name,ingredients,diet,prep_time,cook_time,flavor_profile,course,state,region
Dal tadka,"Toor dal, haldi, jeera, ghee, tomatoes",vegetarian,10,30,spicy,main course,Punjab,North
Fish curry,"Fish, coconut milk, curry leaves, tamarind",non vegetarian,15,25,spicy,main course,Kerala,South
Mystery sweet,"Chhena, sugar",vegetarian,-1,-1,-1,dessert,-1,-1
"""


def tiny_dataset():
    path = Path(tempfile.mkdtemp()) / "indian_food.csv"
    path.write_text(CSV, encoding="utf-8")
    return prepare(load_indian_food(path))


def test_local_csv_is_read_and_normalised():
    df = tiny_dataset()
    assert df["name"].tolist() == ["Dal tadka", "Fish curry", "Mystery sweet"]
    assert df.loc[0, "ingredient_list"] == ["toor dal", "turmeric", "cumin", "ghee", "tomato"]


def test_missing_csv_says_how_to_get_it_instead_of_downloading():
    missing = Path(tempfile.mkdtemp()) / "indian_food.csv"
    try:
        load_indian_food(missing)
    except FileNotFoundError as error:
        assert "kaggle.com/datasets/nehaprabhavalkar/indian-food-101" in str(error)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_minus_one_becomes_missing():
    row = tiny_dataset().iloc[2]
    for column in ["prep_time", "cook_time", "flavor_profile", "state", "region"]:
        assert row[column] != row[column], column  # NaN is the only value not equal to itself


def test_non_veg_words_match_whole_words_only():
    names = ["fish sauce", "eggplant", "egg noodle", "chicken broth", "paneer", "bombay duck"]
    assert non_veg_ingredients(names) == ["fish sauce", "egg noodle", "chicken broth",
                                          "bombay duck"]
    rule = KeywordVegRule().fit([["fish"], ["dal"]], [NON_VEG, VEG])
    assert rule.predict([["prawn", "coconut"], ["paneer"]]).tolist() == [NON_VEG, VEG]


def test_cv_folds_never_exceed_the_rarest_class():
    assert n_splits_for(["a"] * 50 + ["b"] * 3) == 3
    assert n_splits_for(["a"] * 50 + ["b"] * 30) == 5


def test_models_folder_ships_no_dataset_files():
    """Only trained models and their cards are committed: no dataset rows, no dish lookup."""
    shipped = {path.name for path in (MODULE_DIR / "models").iterdir() if path.is_file()}
    assert shipped == {"cuisine_model.onnx", "cuisine_card.json", "veg_model.joblib",
                       "region_model.joblib", "indian_card.json"}, shipped
    card = load_indian_card(MODULE_DIR / "models" / "indian_card.json")
    assert set(card) == {"dataset", "sklearn_version", "dishes", "vocabulary", "veg", "region"}


def test_every_app_option_is_already_canonical():
    """The app feeds multiselect choices back through normalize_ingredient; they must survive."""
    cuisine_card = load_cuisine_card(MODULE_DIR / "models" / "cuisine_card.json")
    indian_card = load_indian_card(MODULE_DIR / "models" / "indian_card.json")
    names = {normalize_ingredient(f) for f in cuisine_card["features"]}
    names |= set(indian_card["vocabulary"])
    unstable = sorted(n for n in names if normalize_ingredient(n) != n)
    assert not unstable, unstable


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} India-track tests passed")
